# Stock Radiance v2.6.0 (ABI 48) Feature Parity Matrix

This document tracks feature parity between unmodified stock Radiance `v2.6.0` (Plugin ABI 48) and the out-of-tree plugins in `radiance-ktq`.

Legend:
- `YES`: Supported and verified on stock Radiance `v2.6.0` (ABI 48).
- `NEXT`: Tracked for a follow-up release.
- `CORE`: Requires upstream Radiance core support (no ABI 48 plugin hook in stock `v2.6.0`).
- `N/A`: Feature does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.6.0` Feature | ABI 48 Hook / CLI Flag | `qwen35_ktq` (`qwen35`) | `qwen35_ktq` (`qwen35moe`) | `qwen4_ktq` (`qwen4*`) | `gemma4_ktq` | `bailing_ktq` | `nemotronh_ktq` | `hyv4flash` | `ricursive_ktq` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism (TP1/2/4) | `--tp 1\|2\|4` | YES | YES | YES | YES | YES | YES | YES | YES |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | NO (stock parity) | YES | YES | YES | YES |
| ABI 48 Kernel Chaining | `chain_pays = RAD_CHAIN_ALWAYS` | YES | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization (`i8` / `i4r` / `i6r`) | `--kv-cache-dtype` | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`) | YES (`bf16`) | YES (`bf16`/`i8`) | YES (`bf16`/`i8`) | YES (`bf16`/`i8`) |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | N/A | N/A | YES | N/A | N/A | N/A | YES | N/A |
| Mid-Chunk State Checkpoint | `ckpt_snap_ok` (`--prefill-tail-snapshot`) | NEXT | NEXT | YES | N/A | NEXT | NEXT | N/A | N/A |
| Lossy TP All-Reduce Wire (`wht6`) | `--tp-wire wht6` (`geom_from`) | YES | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode (`max_out_rows`) | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors (`HcProject`) | `control_vector_ok`, `--control-vector` | YES | YES | YES | YES | YES | YES | YES | YES |
| GDN / SSM F16 State Cache | `state_f16_ok`, `--state-cache-dtype f16` | YES | YES | YES | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` (`pf_weight`) | YES | YES | YES | YES | YES | YES | NEXT | YES |
| Native Speculation (MTP / DFlash / DFly2) | `draft_depth`, `draft_depth_fixed` | YES | YES | YES (MTP / DFlash2) | YES | YES | YES | YES | YES (DFlash2) |
| Coupled Draft Sampling | `--draft-coupling on` | YES (MTP/DFlash2) | YES (MTP/DFlash2) | YES (MTP / DFlash2) | YES (DFlash2) | YES | N/A (LiLiCorr) | YES | YES (depth <= 15) |
| Short-Block Drafting Under Load | `--draft-short-from` | YES | YES | YES (DFlash2) | YES | N/A | N/A | YES | YES |
| Tree Verification (`draft_tree`) | `tree_pays`, `--draft-tree` | YES | YES (opt-in; `tree_pays = 0`) | N/A | YES | N/A | N/A | N/A | N/A |
| KTQ Rerank at TP2 / TP4 | `ktqi_rerank` (`vocab_off`) | YES | YES | YES (DFlash2) | N/A | N/A | N/A | N/A | YES |
| Disk-Backed N-gram / Engram Tables | `--ngram-placement disk` (`RowScale`) | N/A | N/A | YES (FP8 PLE / mapped) | N/A | N/A | N/A | YES | N/A |
| Multimodal Towers (Vision / Audio) | `max_enc_patches`, `max_audio_frames` | YES | YES | YES (ViT BF16) | YES | YES | YES (RADIO) | CORE (vis proc) | N/A |
| Runtime LoRA Adapters | `--lora` (`core/lora/lora.cpp`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) | CORE (`ktqi`) |

Notes on Section 1:
- `kv_stream_ok` (`--kv-resident`) applies only to sparse, block-addressed attention (`qwen4_ktq` and `hyv4flash`, both `kv_stream_ok = 1`). The dense `attn_paged` architectures report `kv_stream_ok = 0` (`N/A`).
- `ckpt_snap_ok` (`--prefill-tail-snapshot`) applies to architectures with recurrent linear state (GDN, KDA, Mamba2). `qwen4_ktq` sets `ckpt_snap_ok = 1`; `qwen35_ktq`, `bailing_ktq`, and `nemotronh_ktq` currently leave `ckpt_snap_ok = 0` (`NEXT`); pure-attention architectures (`gemma4_ktq`, `hyv4flash`, `ricursive_ktq`) are `N/A`.
- `qwen35_ktq` (`qwen35moe`) reports `tree_pays = 0` in `probe()` because linear verification is the default on routed MoE; passing explicit `--draft-tree` (`ctx->draft_tree = 1`) still enables DFlash2 tree verification on MoE.
- Full `i4r` / `i6r` KV cache quantization (`rad_kv_cache_dtype_i4r`) is supported in `qwen35_ktq` and `qwen4_ktq`. `gemma4_ktq`, `nemotronh_ktq`, `hyv4flash`, and `ricursive_ktq` support `bf16` / `i8` only (`rad_kv_cache_dtype`), and `bailing_ktq` supports `bf16` only.
- All 6 dual-claim `*_ktq.so` plugins register both canonical `("<arch>", "ktq")` and legacy `("<arch>", "exl3")` ABI 48 claims through `r0.8.0` so existing EXL3-V3 containers load unchanged (compat removal tracked in #71 for `r0.9.0`).
- `qwen4_ktq` (`qwen4moe`) is at `Beta / WIP` for `Qwen/Qwen4-35B-A3B` (`qwen4exp` and `qwen4` at `Early Preview`), live-verified on R9700 (`gfx1201`) with DFlash2, native MTP, lossless FP8 E4M3 PLE resident in RAM, QSA 5.8K needle, 27-block BF16 vision tower, and OpenAI tool calls.
- On `--draft-coupling on`, `qwen35_ktq` (`DFlash1`), `gemma4_ktq` (`DFlash1` and assistant head), and `nemotronh_ktq` (`LiLiCorr`) return `RAD_E_UNSUPPORTED` because those drafters have no coupled walk in stock Radiance.

## 2. Kernel Plugin Parity (`ktqi`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`)

| Kernel Capability | Stock `v2.6.0` Reference | OOT Status | Notes |
|---|---|---|---|
| KTQ Dense (`mad`, 1/8 steps) | Standalone OOT (`exl3i` removed from stock since `v2.5.0`) | YES | Includes AQ v8 (`KTQI_IFACE_VERSION = 8`, 129-row A8/AQ threshold), KS slab verify (17..128 rows), INT8 VERIFY chosen per model by the architecture plugin (`common/ktq_arch/ktq_kernel_opts.h`: qwen35_ktq on to 5.1 bpw, qwen4_ktq on, others off; no environment variable), `DEC_PREP` single-rotation decode, 0-spill `ktqi_mad_gemv_kernel`, and 0-spill `waves_per_eu(6, 6)` on `ktqi_a8_gemm_kernel` and all 11 `ktqi_a8_gemmd_kernel` specializations |
| KTQ MoE (`gate_up`, `down`, `up`) | Standalone OOT | YES | Extended with ungated `moe_ktq_up` (`relu2`), width-sharded TP2/TP4 experts, `sudot4` byte-sum `dot_run` + INT8 WMMA (`wmma_i32_16x16x16_iu8`) + empirical `auto` dispatch, `SideOps` (`shared_side`), `TH_LOAD_NT`, KTQ shared experts |
| ABI 48 Chaining (`rad_kernel_chain`) | `libr4d` (`r4dchain`) | YES | Automated `tools/chain_scalar_audit_oot.py --check` in `verify_oot.sh` covers `ktqi`, `libr4d_hy4flash`, `libr4d_ricursive`, and `libr4d_qwen4moe` (`0` bad) |
| KTQ Token Embeddings & Rerank | `embed_ktqi`, `embed_tq`, `ktqi_rerank` | YES | Chained decode/verify forms, `vocab_off` supported for TP2/TP4, dual-read `exl3i` encoding compat |
| Hy4 Disk-Backed `embed_lookup_q` | `libavx` (scalar scale only) | YES | OOT host row in `libr4d_hy4flash` adds per-row `RowScale` + `O_DIRECT` / `pread` without touching stock core |
| Minimal Kernel Footprint | `libr4d_ricursive` (5 ops / 7 kernel rows), `libr4d_qwen4moe` (1 op / 1 kernel row: `qsa_score_bf16_h16`) | YES | Stock `v2.6.0` `libr4d.so` natively provides base Qwen4-35B-A3B QSA (`h256/bs4/gqa4&8`) and DFlash2 (`h128/gqa8w`) attention; `libr4d_qwen4moe.so` keeps `qsa_score_bf16_h16` and hosts upcoming lossless BF16-HC / DFlash2 / QSA fusions. `libr4d_ricursive` ships 4 Ricursive delta ops plus a chained vectorized `swiglu_clamped_bf16` override. `libr4d_hy4flash` is pruned to 19 HIP units, 100 kernel rows, and 77 exact schemas (`0` orphan schemas), delegating all stock GEMM, MoE, AR, and sampler ops to stock `libr4d.so` and `libgeneric.so` |

## 3. Known Upstream Core Boundaries (Stock `v2.6.0`)

1. **Runtime LoRA on `ktqi_dense`:** Stock `core/lora/lora.cpp` binds `lora_shrink`/`lora_expand` only to `gemm_nt`, `gemm_nt_bias`, `gemm_nt_q`, and `gemm_nt_q_bias`. Plain BF16 projections (such as BF16 `shared_expert.down_proj` guarded by `rad_lora_source_targeted`) remain compatible, while LoRA directly on `ktqi_dense` weights requires an upstream `core/lora` update.
2. **Hy4 Vision Processor and Jinja `str.format()`:** Stock `v2.6.0` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 48 has no vision-processor plugin hook). Use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on unmodified stock `v2.6.0`.
3. **Hermes JSON-in-XML Tool Calls (`ricursive_ktq` / Ripple-65B):** Stock `v2.6.0` `core/text/chatfmt.cpp` does not yet support Hermes `TAG_WITH_JSON` (`<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`) in `RadChatFormat` or template auto-detection. `kRicursiveChatFormat` declares `<think>`/`</think>` reasoning tags cleanly; OpenAI `tools=[...]` support for Ripple-65B awaits upstream `core/text/chatfmt.cpp` Hermes JSON-in-tag support.
