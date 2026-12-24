# Stock Radiance v2.13.0 (ABI 53) Feature Parity Matrix

This matrix compares unmodified stock Radiance `v2.13.0` (Plugin ABI 53) against the out-of-tree plugins in `radiance-ktq`.

Legend:
- `YES`: Supported and verified on stock Radiance `v2.13.0` (ABI 53).
- `CORE`: Requires upstream Radiance core support (no ABI 53 hook in stock `v2.13.0`).
- `N/A`: Does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.13.0` Feature | ABI 53 Hook / CLI Flag | `qwen35` | `qwen35moe` | `qwen4_ktq` | `gemma4_ktq` | `bailing_ktq` | `nemotronh_ktq` | `hyv4flash` | `ricursive_ktq` | `deepseek41_ktq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism | `--tp 1\|2\|4\|8` | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1/2/4) | YES (1..8) |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | NO (stock) | YES | YES | YES | YES | YES |
| ABI 53 Kernel Chaining | `chain_pays` | YES | YES | YES | YES | YES | YES | YES | YES | YES |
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
- All 12 shipped architecture plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `ricursive_ktq`, `deepseek41_ktq`, `museglimmer_ktq`, `nemochonk_ktq`, plus `hyv4flash.so` dual-claiming `ktq`/`exl3` alongside legacy unquantised) register canonical `("<arch>", "ktq")` and legacy `("<arch>", "exl3")` claims. Existing EXL3-V3 containers load unchanged.
- `nemochonk_ktq` (Tier 1, built and shipped by default on Radiance `v2.12.0`) serves NemoChonk-Nano-95B-A7B (`TP2`/`TP4`) and NemoChonk-Flash-422B-A24B (`TP4`/`TP8`) with hybrid per-layer KTQ-v1 + Ragged-KTQ-v1 + native MXFP4 routed experts, `IQ8R` trunk/LM head (both `g=256` and uniform `all-g128` linears), FP8 sparse-MQA KV cache (`kv_fp8_ok=1`), stock `v2.12.0` fused `moe_gemm_q_relu2_fp8` / 22-operand `gdp_update` / `mqa_attn_sparse` (`o_q`/`o_scale`), fused prefill wide-residual (exact `ARC2` and 6-bit `wht6` AR), default-on lane-1 prefill overlap (`RADIANCE_NEMO_PREFILL_OVERLAP=1`, `0` disables), 64 MiB MALL score slicing, packed 3840 AR, TP2/TP4/TP8 SDSA indexer and attention row sharding (`RADIANCE_NEMO_SHARD_DSA=1`), and coupled serial MTP with 2-bit `DraftHeadQ2` (plus MTP SDSA pruning), paired with `libr4d_nemochonk.so` (`280` kernels, `0` spills, P2P + non-P2P host-mailbox `_host` AR twins).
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
| `ktqi` MoE (`gate_up`/`up`/`down`/`down_gather`/`_mod4`/`_ragged`) | YES | Width-sharded TP and EP, Ragged-KTQ-v1 (`KTQI_MOE_IFACE_VERSION = 8`, 1D compact ragged tile worklist + ragged decode `ksn=2`), latent MoE hidden/intermediate dims, `relu2` ungated up, default prefill fused `h_a8` (`KTQI_MOE_H_A8=1`), layer-shared `suh` I8 prefill (`KTQI_MOE_SHARED_SUH=1`, CBG=2 `up`/SSUH), mapped pinned host seqlock, `BM=128` zero-spill down, deterministic int32 `down_gather`, 4-class `_mod4` ETP, smooth decode K-split, ABI 52 `plugin-options:`, `SideOps`, optional protected BF16 outlier experts. |
| ABI 52 Kernel Chaining (`rad_kernel_chain`) | YES | Unbounded GPU kernel chaining enabled by default (`RADIANCE_CHAIN_UNBOUNDED=1` on Radiance `v2.12.0`); automated `tools/chain_scalar_audit_oot.py --check` (`0` bad) covers all `9` packaged HIP kernel plugins (`ktqi.so` + `8` `libr4d_*` libraries). |
| KTQ Embeddings & Rerank | YES | `embed_ktqi`, `embed_tq`, `embed_lookup_packed` (`ktq_hpack` lossless Huffman host tables and per-row `int8` planes), `embed_lookup_eblock` (`ktq_eblock` lossless BF16 block tables), and `ktqi_rerank` with `vocab_off` and legacy `exl3i` compatibility. |
| Delta Kernel Plugins (`libr4d_*`) | YES | `libr4d_qwen4_prefill` (zero-LDS `BQ=2`/`BQ=4` QSA prefill), `libr4d_qwen4moe` (BF16 WMMA HC Form G/S + Wave32 WMMA `qsa_score_h16` + opt-in f32 router/residual, `0` stock overrides), `libr4d_nemochonk` (F32 WMMA, exact+WHT6 10 MiB / 64-block wide-resid TP2/TP4/TP8 AR, packed 3840 AR, TP2/TP4/TP8 SDSA exchange, `bs16_fast` DSA score, `H=32 BQ=1` + fused `o_q` MQA, MTP, MXFP4 zskip+prefetch decode, 64-WG + Flash `VS=4` GDP, 66-WG PLE, `kpar2` `KW=2`, P2P + host AR twins), `libr4d_hy4flash` (16-head/i8 DSA, i8 latent KV, QSA select, 2-rank AR iHC junctions, `0` stock overrides), `libr4d_ricursive` (SWA fast path + chained `swiglu_clamped_bf16`), `libr4d_museglimmer` (WMMA `GQA=16`/`GQA=8` attention + sigmoid gate + tree verify, wave-packed QK-norm/RoPE/KV, 128-bit TP2/TP4 AR-sandwich, WMMA logits+softcap, chained BF16 rerank, P2P + host AR twins), `libr4d_bailing` (chained fused grouped sigmoid router GEMM + top-k scatter; stock `libr4d` provides MLA expand on `v2.12.0`), `libr4d_deepseek41` (ABI 52 8-rank mHC collectives, fused KV, GGML pair, MXFP4, sparse fast, router, DSpark walk, `0` spills). |

## 3. Known Upstream Core Boundaries (Stock `v2.13.0`)

1. **Runtime LoRA on `ktqi_dense`:** Stock `core/lora/lora.cpp` binds LoRA only to `gemm_nt*` ops. Plain BF16 projections remain LoRA-compatible, while LoRA on `ktqi_dense` requires an upstream `core/lora` update.
2. **Hermes JSON-in-XML Tool Calls (`ricursive_ktq` / Ripple-65B):** Stock `v2.12.0` `core/text/chatfmt.cpp` lacks Hermes `TAG_WITH_JSON` tool parsing. `<think>` reasoning works; OpenAI `tools=[...]` awaits upstream `chatfmt.cpp` support.
