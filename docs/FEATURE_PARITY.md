# Stock Radiance v2.9.0 (ABI 50) Feature Parity Matrix

This document tracks feature parity between unmodified stock Radiance `v2.9.0` (Plugin ABI 50) and the out-of-tree plugins in `radiance-ktq`.

Legend:
- `YES`: Supported and verified on stock Radiance `v2.9.0` (ABI 50).
- `NEXT`: Tracked for a follow-up release.
- `CORE`: Requires upstream Radiance core support (no ABI 50 plugin hook in stock `v2.9.0`).
- `N/A`: Feature does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.9.0` Feature | ABI 50 Hook / CLI Flag | `qwen35_ktq` (`qwen35`) | `qwen35_ktq` (`qwen35moe`) | `qwen4_ktq` (`qwen4*`) | `gemma4_ktq` | `bailing_ktq` | `nemotronh_ktq` | `hyv4flash` | `ricursive_ktq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism (TP1/2/4) | `--tp 1\|2\|4` | YES | YES | YES | YES | YES | YES | YES | YES |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | NO (stock parity) | YES | YES | YES | YES |
| ABI 50 Kernel Chaining | `chain_pays = RAD_CHAIN_ALWAYS` | YES | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization (`i8` / `i4r` / `i6r`) | `--kv-cache-dtype` | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`) | YES (`bf16`) | YES (`bf16`/`i8`) | YES (`bf16`/`i8`) | YES (`bf16`/`i8`) |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | N/A | N/A | YES | N/A | N/A | N/A | YES | N/A |
| Mid-Chunk State Checkpoint | `ckpt_snap_ok` (`--prefill-tail-snapshot`) | YES | YES | YES | N/A | YES | YES | N/A | N/A |
| Lossy TP All-Reduce Wire (`wht6`) | `--tp-wire wht6` (`geom_from`) | YES | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode (`max_out_rows`) | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors (`HcProject`) | `control_vector_ok`, `--control-vector` | YES | YES | YES | YES | YES | YES | YES | YES |
| GDN / SSM F16 State Cache | `state_f16_ok`, `--state-cache-dtype f16` | YES | YES | YES | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` (`pf_weight`) | YES | YES | YES | YES | YES | YES | YES | YES |
| Native Speculation (MTP / DFlash / DFly2) | `draft_depth`, `draft_depth_fixed` | YES | YES | YES (MTP / DFlash2) | YES | YES | YES | YES | YES (DFlash2) |
| Coupled Draft Sampling | `--draft-coupling on` | YES (MTP/DFlash2) | YES (MTP/DFlash2) | YES (MTP / DFlash2) | YES (DFlash2) | YES | N/A (LiLiCorr) | YES | YES (depth <= 15) |
| Short-Block Drafting Under Load | `--draft-short-from` | YES | YES | YES (DFlash2) | YES | N/A | N/A | YES | YES |
| Tree Verification (`draft_tree`) | `tree_pays`, `--draft-tree` | YES | YES (opt-in; `tree_pays = 0`) | N/A | YES | N/A | N/A | N/A | N/A |
| KTQ Rerank at TP2 / TP4 | `ktqi_rerank` (`vocab_off`) | YES | YES | YES (DFlash2) | N/A | N/A | N/A | N/A | YES |
| Disk-Backed N-gram / Engram Tables | `--ngram-placement disk` (`RowScale`) | N/A | N/A | YES (FP8 / 4-bit affine PLE) | N/A | N/A | N/A | YES | N/A |
| Multimodal Towers (Vision / Audio) | `max_enc_patches`, `max_audio_frames` | YES | YES | YES (ViT BF16) | YES | YES | YES (RADIO) | YES (ViT BF16) | N/A |
| Runtime LoRA Adapters | `--lora` (`core/lora/lora.cpp`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) |

Notes on Section 1:
- `kv_stream_ok` (`--kv-resident`) applies only to sparse, block-addressed attention (`qwen4_ktq` and `hyv4flash`, both `kv_stream_ok = 1`). The dense `attn_paged` architectures report `kv_stream_ok = 0` (`N/A`).
- `ckpt_snap_ok` (`--prefill-tail-snapshot`) applies to architectures with recurrent linear state (GDN, KDA, Mamba2). `qwen35_ktq`, `qwen4_ktq`, `bailing_ktq`, and `nemotronh_ktq` all set `ckpt_snap_ok = 1` and emit `rad_ckpt_snap` at `ckpt_cut`; pure-attention architectures (`gemma4_ktq`, `hyv4flash`, `ricursive_ktq`) are `N/A`.
- `qwen35_ktq` (`qwen35moe`) reports `tree_pays = 0` in `probe()` because linear verification is the default on routed MoE; passing explicit `--draft-tree` (`ctx->draft_tree = 1`) still enables DFlash2 tree verification on MoE.
- Full `i4r` / `i6r` KV cache quantization (`rad_kv_cache_dtype_i4r`) is supported in `qwen35_ktq` and `qwen4_ktq`. `gemma4_ktq`, `nemotronh_ktq`, `hyv4flash`, and `ricursive_ktq` support `bf16` / `i8` only (`rad_kv_cache_dtype`), and `bailing_ktq` supports `bf16` only.
- All 7 dual-claim `*_ktq.so` plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `ricursive_ktq`, `deepseek41_ktq`) register both canonical `("<arch>", "ktq")` and legacy `("<arch>", "exl3")` ABI 50 claims so existing EXL3-V3 containers load unchanged.
- `deepseek41_ktq` (community-contributed TP8 DeepSeek-V4.1-Flash KTQ architecture plugin) supports 4-class `_mod4` ETP (`RADIANCE_DS41_ETP=1`), mixed GGUF + KTQ containers, native `mxfp4a8` DSpark, ABI 50 `rad_decl_op_optional` fusion probing, and `v2.9.0` `#999`/`#1000` parity; see [`plugins/deepseek41_ktq/README.md`](../plugins/deepseek41_ktq/README.md).
- `qwen4_ktq` (`qwen4moe`) is Tier 1 (`First Citizen`) for `Qwen/Qwen4-35B-A3B` (`qwen4exp` and `qwen4` at Tier 4 `WIP`), live-verified on R9700 (`gfx1201`) with DFlash2 (TP1/TP2/TP4), native MTP, `--prefill-span`, FP8 E4M3 and 4-bit per-group affine (`embed_lookup_planes`) PLE resident in RAM, QSA 5.8K needle, 27-block BF16 vision tower, and OpenAI tool calls.
- On `--draft-coupling on`, `qwen35_ktq` (`DFlash1`), `gemma4_ktq` (`DFlash1` and assistant head), and `nemotronh_ktq` (`LiLiCorr`) return `RAD_E_UNSUPPORTED` because those drafters have no coupled walk in stock Radiance.

## 2. Kernel Plugin Parity (`ktqi`, `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`)

| Kernel Capability | Stock `v2.9.0` Reference | OOT Status | Notes |
|---|---|---|---|
| KTQ Dense (`mad`, 1/8 steps) | Standalone OOT (`exl3i` removed from stock since `v2.5.0`) | YES | Includes AQ v10 (`KTQI_IFACE_VERSION = 10`, 129-row A8/AQ threshold, 208 MiB A8 chunk cap, `psplit` TP2+ head split, fused `swiglu_clamped`, fused Gemma 4 sandwich norm), `JOIN` / `JOIN3` fractional-rate loads, 8 KiB LDS `ktqi_mad_gemv_kernel`, KS slab verify (17..128 rows), INT8 VERIFY chosen per model (`common/ktq_arch/ktq_kernel_opts.h`), `DEC_PREP` single-rotation decode, and 0-spill `waves_per_eu(6, 6)` on `ktqi_a8_gemm_kernel` and all 11 `ktqi_a8_gemmd_kernel` specializations |
| KTQ MoE (`gate_up`, `down`, `up`, `down_gather`, `_mod4`) | Standalone OOT | YES | Extended with ungated `moe_ktq_up` (`relu2`), deterministic int32 `moe_ktq_down_gather` (including `top_k >= 9` accumulator scaling), 4-class `_mod4` ETP ops, fused `gate_up` I8 prefill prep, width-sharded TP2/TP4 experts, `sudot4` byte-sum `dot_run` + INT8 WMMA (`MT = 1` `DBUF`), smooth decode K-split (`48 -> 8, 96 -> 4, 128 -> 2` + narrow-`N` `down`), density-aware 128/512-expert `rw` guard, ABI 50 `plugin-options:` (`moe-mode`, `moe-h-a8`, `moe-i8-wide-mult`, `moe-ksn`), `SideOps` (`shared_side`), optional protected BF16 outlier experts, `TH_LOAD_NT`, and KTQ shared experts |
| ABI 50 Chaining (`rad_kernel_chain`) | `libr4d` (`r4dchain`) | YES | Automated `tools/chain_scalar_audit_oot.py --check` in `verify_oot.sh` covers `ktqi`, `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`, and `libr4d_qwen4_prefill` (`0` bad) |
| KTQ Token Embeddings & Rerank | `embed_ktqi`, `embed_tq`, `ktqi_rerank` | YES | Chained decode/verify forms, `vocab_off` supported for TP2/TP4, dual-read `exl3i` encoding compat |
| Hy4 Disk-Backed `embed_lookup_q` | `libavx` (`avx_embed_lookup_q`, per-row scale + `pread`) | YES | Stock `v2.9.0` `libavx.so` natively serves disk-backed per-row-scaled `embed_lookup_q`; `libr4d_hy4flash` delegates directly to stock `libavx.so` and `libgeneric.so` |
| Minimal Kernel Footprint | `libr4d_bailing` (2 ops / 2 rows), `libr4d_qwen4_prefill` (1 op / 2 rows), `libr4d_ricursive` (8 ops / 10 rows), `libr4d_qwen4moe` (5 ops / 7 rows, 0 stock overrides), `libr4d_hy4flash` (12 ops / 19 rows, 0 stock overrides) | YES | `libr4d_bailing.so` provides BF16 WMMA `mla_expand_paged` and `mla_expand_rows` (`0` spills, `0` scratch), giving up to `2.38x` long-context Ling MLA prefill speedup. `libr4d_qwen4_prefill.so` provides zero-LDS `BQ=2` (`gqa=8`) and `BQ=4` (`gqa=4`) sparse QSA prefill (`0` spills, `0` scratch, `0` waterfalls). Stock `v2.9.0` `libr4d.so` natively includes Qwen4-35B-A3B QSA, `qsa_work_bkey_tail`, DFlash2 fused convs, and chained BF16-HC (`hc_write`, `hc_read`, `hc_write_read`), plus Hy4-flash trunk, MLA sink, Engram, iHC, DFly2, indexer, and vision ops; `libr4d_qwen4moe.so` and `libr4d_hy4flash.so` are pruned to pure OOT-only deltas with `0` stock overrides. `libr4d_ricursive` ships Ricursive delta ops, SWA interior fast path, fused MXFP4 DFlash2 conv/actq, and chained `swiglu_clamped_bf16` (chain cap 64) |

## 3. Known Upstream Core Boundaries (Stock `v2.9.0`)

1. **Runtime LoRA on `ktqi_dense`:** Stock `core/lora/lora.cpp` binds `lora_shrink`/`lora_expand` only to `gemm_nt`, `gemm_nt_bias`, `gemm_nt_q`, and `gemm_nt_q_bias`. Plain BF16 projections (such as BF16 `shared_expert.down_proj` guarded by `rad_lora_source_targeted`) remain compatible, while LoRA directly on `ktqi_dense` weights requires an upstream `core/lora` update.
2. **Hermes JSON-in-XML Tool Calls (`ricursive_ktq` / Ripple-65B):** Stock `v2.9.0` `core/text/chatfmt.cpp` does not yet support Hermes `TAG_WITH_JSON` (`<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`) in `RadChatFormat` or template auto-detection. `kRicursiveChatFormat` declares `<think>`/`</think>` reasoning tags cleanly; OpenAI `tools=[...]` support for Ripple-65B awaits upstream `core/text/chatfmt.cpp` Hermes JSON-in-tag support.

Note: Hy4 vision processing (`core/mm/processor.cpp`) and Jinja `str.format()` (`core/text/minja`) are now supported natively in stock Radiance `v2.9.0` (verified live on TP2 `hyv4flash.so` + `libr4d_hy4flash.so`; `#12` closed).
