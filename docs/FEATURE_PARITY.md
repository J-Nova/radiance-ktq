# Stock Radiance v2.11.0 (ABI 52) Feature Parity Matrix

This matrix compares unmodified stock Radiance `v2.11.0` (Plugin ABI 52) against the out-of-tree plugins in `radiance-ktq`.

Legend:
- `YES`: Supported and verified on stock Radiance `v2.11.0` (ABI 52).
- `CORE`: Requires upstream Radiance core support (no ABI 52 hook in stock `v2.11.0`).
- `N/A`: Does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.11.0` Feature | ABI 52 Hook / CLI Flag | `qwen35` | `qwen35moe` | `qwen4_ktq` | `gemma4_ktq` | `bailing_ktq` | `nemotronh_ktq` | `hyv4flash` | `ricursive_ktq` | `deepseek41_ktq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism | `--tp 1\|2\|4\|8` | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1..8) |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | NO (stock) | YES | YES | YES | YES | YES |
| ABI 52 Kernel Chaining | `chain_pays` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization | `--kv-cache-dtype` | `bf16/i8/i4r/i6r` | `bf16/i8/i4r/i6r` | `bf16/i8/i4r/i6r` | `bf16/i8` | `bf16` | `bf16/i8` | `bf16/i8` | `bf16/i8` | `bf16/fp8` |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | N/A | N/A | YES | N/A | N/A | N/A | YES | N/A | N/A |
| Mid-Chunk State Checkpoint | `ckpt_snap_ok` | YES | YES | YES | N/A | YES | YES | N/A | N/A | N/A |
| Lossy TP Wire (`wht6`) | `--tp-wire wht6` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors | `control_vector_ok` | YES | YES | YES | YES | YES | YES | YES | YES | NO |
| GDN / SSM F16 State | `state_f16_ok` | YES | YES | YES | N/A | YES | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` | YES | YES | YES | YES | YES | YES | YES | YES | N/A |
| Native Speculation | `draft_depth` | YES | YES | MTP / DFlash2 | YES | YES | YES | DFly2 | DFlash2 | DSpark (`mxfp4a8`) |
| Coupled Draft Sampling | `--draft-coupling on` | MTP/DF2 | MTP/DF2 | MTP/DF2 | DF2 | YES | N/A | YES | YES (<=15) | NO |
| Short-Block Drafting | `--draft-short-from` | YES | YES | DFlash2 | YES | N/A | N/A | YES | YES | N/A |
| Tree Verification | `tree_pays`, `--draft-tree` | YES | Opt-in (`0`) | N/A | YES | N/A | N/A | N/A | N/A | N/A |
| KTQ Rerank (TP2/TP4) | `ktqi_rerank` (`vocab_off`) | YES | YES | DFlash2 | DFlash2 | N/A | N/A | N/A | YES | N/A |
| Disk N-gram / Engram | `--ngram-placement disk` | N/A | N/A | YES (PLE) | N/A | N/A | N/A | YES | N/A | YES (Engram) |
| Multimodal Towers | `max_enc_patches` / audio | ViT BF16 | ViT BF16 | ViT BF16 | ViT + Audio | ViT BF16 | RADIO | ViT BF16 | N/A | ViT BF16 |
| Runtime LoRA on `ktqi` | `--lora` (`core/lora`) | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE | CORE |

Notes:
- All 12 shipped architecture plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `ricursive_ktq`, `deepseek41_ktq`, `museglimmer_ktq`, `nemochonk_ktq`, plus `hyv4flash.so` claiming `("hyv4flash", "")` alongside `("hyv4flash", "ktq")`) register canonical `("<arch>", "ktq")` claims only. Retired legacy `exl3` / `exl3i` containers and `exl3.act.*` metadata keys are explicitly refused with a migration diagnostic pointing to `rad-convert`.
- `nemochonk_ktq` (Tier 1, built and shipped by default on Radiance `v2.11.0`) serves hybrid per-layer KTQ-v1 + native MXFP4 routed experts, `IQ8R` trunk/LM head (both `g=256` and uniform `all-g128` linears), FP8 sparse-MQA KV cache (`kv_fp8_ok=1`), stock `v2.11.0` fused `moe_gemm_q_relu2_fp8` / 22-operand `gdp_update` / `mqa_attn_sparse` (`o_q`/`o_scale`), fused prefill wide-residual (exact `ARC2` and 6-bit `wht6` AR), default-on lane-1 prefill overlap (`RADIANCE_NEMO_PREFILL_OVERLAP=1`, `0` disables), 64 MiB MALL score slicing, packed 3840 AR, TP2 SDSA row sharding, and coupled serial MTP with 2-bit `DraftHeadQ2` (plus MTP SDSA pruning), paired with `libr4d_nemochonk.so` (`40` schemas, `97` kernels, `0` spills, P2P + non-P2P host-mailbox `_host` AR twins).
- `museglimmer_ktq` serves Meta Muse Glimmer 1.0 and 1.5 30B dense KTQ-v1 (`TP1`/`TP2`/`TP4`, 1M context, hybrid 3:1 sliding-window + full attention with YaRN, attention output sigmoid gate, dual-epsilon sandwich RMSNorm, BF16 Pixtral vision with `v2.11.0` compressed video support, official DFlash-2 + DFlash-1 speculation with opt-in 16-node lossless tree verify via `RADIANCE_MUSE_DRAFT_TREE=1`, `RAD_CHAIN_ALWAYS`), auto-loading `libr4d_museglimmer.so` (`13` schemas, `29` chained kernels [`27` base + `2` `_host` twins], `0` spills, P2P + non-P2P host-mailbox `_host` AR twins, ABI 52 `rad_kernel_collective()==2` early link-gate release, chained WMMA `GQA=16` attention + fused sigmoid gate, precomputed RoPE table, and persistent WMMA logits+softcap).
- `nemotron35_embed_ktq` serves `TP1` bidirectional `/v1/embeddings` and `/v1/rerank` (`Mistral3Model` / `Mistral3ForSequenceClassification`, zero KV cache, BF16 Pixtral vision, `RAD_CHAIN_ALWAYS`).
- `nemotron35_decision_ktq` serves `TP1` bidirectional single-pass decision logits (`NemotronForDecision`, `ministral3`, zero KV cache, `RAD_CHAIN_ALWAYS`) over `/v1/completions` and `--kld`, paired with the engine-neutral `tools/decision_proxy.py` for `/v1/systemone` and `/v1/decisions`.
- `kv_stream_ok` applies only to sparse block-addressed attention (`qwen4_ktq`, `hyv4flash`).
- `ckpt_snap_ok` applies only to recurrent linear-state models (`qwen35_ktq`, `qwen4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemochonk_ktq`).
- On `--draft-coupling on`, DFlash1 (`qwen35_ktq`, `gemma4_ktq`), Gemma 4 assistant heads, LiLiCorr (`nemotronh_ktq`), and DSpark (`deepseek41_ktq`) are not supported because stock Radiance has no coupled walk for them.
- `deepseek41_ktq` adds community TP8 support (`RADIANCE_DS41_ETP=1`, 4-class `_mod4` ETP, mixed GGUF + KTQ, per-layer trunk MXFP4, `f32` indexer `all_gather`, `mxfp4a8` DSpark). See [`plugins/deepseek41_ktq/README.md`](../plugins/deepseek41_ktq/README.md).

## 2. Kernel Plugin Parity

| Kernel Capability | Status | Summary |
|---|---|---|
| `ktqi` Dense (`mad`, 1/8 steps) | YES | AQ v10 (`KTQI_IFACE_VERSION = 10`), 129-row A8 threshold, `psplit`, `JOIN`/`JOIN3` fractional loads, 8 KiB LDS MAD GEMV, KS slab, per-model INT8 verify, 0-spill `gemmd`. |
| `ktqi` MoE (`gate_up`/`up`/`down`/`down_gather`/`_mod4`) | YES | Width-sharded TP and EP, latent MoE hidden/intermediate dims, `relu2` ungated up, layer-shared `suh` I8 prefill (`KTQI_MOE_SHARED_SUH=1`, CBG=2 `up`/SSUH), mapped pinned host seqlock, `BM=128` zero-spill down, deterministic int32 `down_gather`, 4-class `_mod4` ETP, smooth decode K-split, ABI 52 `plugin-options:`, `SideOps`, optional protected BF16 outlier experts. |
| ABI 52 Kernel Chaining (`rad_kernel_chain`) | YES | Automated `tools/chain_scalar_audit_oot.py --check` (`0` bad) covers all `8` packaged HIP kernel plugins (`ktqi.so` + `7` `libr4d_*` libraries). |
| KTQ Embeddings & Rerank | YES | `embed_ktqi`, `embed_tq`, `embed_lookup_packed` (`ktq_hpack` lossless Huffman host tables and per-row `int8` planes), and `ktqi_rerank` with `vocab_off`. |
| Delta Kernel Plugins (`libr4d_*`) | YES | `libr4d_qwen4_prefill` (1 schema / 2 kernels, zero-LDS `BQ=2`/`BQ=4` QSA prefill), `libr4d_qwen4moe` (19 schemas / 23 kernels, BF16 WMMA HC Form G/S + Wave32 WMMA `qsa_score_h16` + opt-in f32 router/residual, `0` stock overrides), `libr4d_nemochonk` (40 schemas / 97 kernels, F32 WMMA, exact+WHT6 wide-resid AR, packed 3840 AR, TP2 SDSA exchange, `bs16_fast` DSA score, fused `o_q` MQA, MTP, MXFP4 zskip+prefetch decode, 64-WG GDP, 66-WG PLE, kpar2, P2P + host AR twins), `libr4d_hy4flash` (12 schemas / 15 kernels, `0` stock overrides), `libr4d_ricursive` (5 schemas / 7 kernels, SWA fast path + chained `swiglu_clamped_bf16`), `libr4d_museglimmer` (13 schemas / 29 chained kernels, WMMA `GQA=16` attention + sigmoid gate + tree verify, wave-packed QK-norm/RoPE/KV, 128-bit AR-sandwich, WMMA logits+softcap, P2P + host TP2 AR twins), `libr4d_bailing` (1 schema / 1 kernel, chained `router_sigmoid_group_topk_scatter`; stock `libr4d` provides MLA expand on `v2.11.0`). |

## 3. Known Upstream Core Boundaries (Stock `v2.11.0`)

1. **Runtime LoRA on `ktqi_dense`:** Stock `core/lora/lora.cpp` binds LoRA only to `gemm_nt*` ops. Plain BF16 projections remain LoRA-compatible, while LoRA on `ktqi_dense` requires an upstream `core/lora` update.
2. **Hermes JSON-in-XML Tool Calls (`ricursive_ktq` / Ripple-65B):** Stock `v2.11.0` `core/text/chatfmt.cpp` lacks Hermes `TAG_WITH_JSON` tool parsing. `<think>` reasoning works; OpenAI `tools=[...]` awaits upstream `chatfmt.cpp` support.
3. **Muse Glimmer 1.5 Chat Template and Multi-Channel Framing (`museglimmer_ktq`):** Stock `v2.11.0` lacks the Muse Glimmer multi-channel chat-template fix tracked upstream in [StillDeadcode/radiance#1433](https://codeberg.org/StillDeadcode/radiance/pulls/1433) and [StillDeadcode/radiance#1473](https://codeberg.org/StillDeadcode/radiance/issues/1473), so raw channel tags can leak into chat responses on unmodified `stilldeadcode/radiance:2.11.0`. Because chat-template rendering runs inside the core binary, this will resolve automatically once the upstream fix lands in a Radiance release.
