# Stock Radiance v2.5.0 (ABI 47) Feature Parity Matrix

This document tracks feature parity between unmodified stock Radiance `v2.5.0` (Plugin ABI 47) and the out-of-tree plugins in `radiance-exl3-oot`.

Legend:
- `YES`: Supported and verified in `exl3-2.5.0-r0.5.1`.
- `NEXT`: Tracked for a follow-up release.
- `CORE`: Requires upstream Radiance core support (no ABI 47 plugin hook in stock `v2.5.0`).
- `N/A`: Feature does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.5.0` Feature | ABI 47 Hook / CLI Flag | `qwen35_exl3` (`qwen35`) | `qwen35_exl3` (`qwen35moe`) | `qwen4_exl3` (`qwen4*`) | `gemma4_exl3` | `bailing_exl3` | `nemotronh_exl3` | `hyv4flash` | `ricursive_exl3` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism (TP1/2/4) | `--tp 1\|2\|4` | YES | YES | YES | YES | YES | YES | YES | YES |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | YES | YES | YES | YES | YES |
| ABI 47 Kernel Chaining | `chain_pays = RAD_CHAIN_ALWAYS` | YES | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization (`i8` / `i4r` / `i6r`) | `--kv-cache-dtype` | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES (`bf16`/`i8`/`i4r`/`i6r`) | YES | YES (`bf16`) | YES | YES (`i8` / `bf16`) | YES |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | N/A | N/A | YES (QSA) | N/A | N/A | N/A | YES | N/A |
| Lossy TP All-Reduce Wire (`wht6`) | `--tp-wire wht6` (`geom_from`) | YES | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode (`max_out_rows`) | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors (`HcProject`) | `control_vector_ok`, `--control-vector` | YES | YES | YES | YES | YES | YES | YES | YES |
| GDN / SSM F16 State Cache | `state_f16_ok`, `--state-cache-dtype f16` | YES | YES | YES | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` (`pf_weight`) | YES | YES | YES | YES | YES | YES | NEXT | YES |
| Native Speculation (MTP / DFlash / DFly2) | `draft_depth`, `draft_depth_fixed` | YES | YES | YES (MTP / DFlash2) | YES | YES | YES | YES | YES (DFlash2) |
| Coupled Draft Sampling | `--draft-coupling on` | YES (MTP/DFlash2) | YES (MTP/DFlash2) | YES (MTP / DFlash2) | YES (DFlash2) | YES | N/A (LiLiCorr) | YES | YES (depth <= 8) |
| Short-Block Drafting Under Load | `--draft-short-from` | YES | YES | N/A | YES | N/A | N/A | YES | YES |
| Tree Verification (`draft_tree`) | `tree_pays`, `--draft-tree` | YES | YES | N/A | YES | N/A | N/A | N/A | N/A |
| EXL3 Rerank at TP2 / TP4 | `exl3i_rerank` (`vocab_off`) | YES | YES | YES (DFlash2) | N/A | N/A | N/A | N/A | YES |
| Disk-Backed N-gram / Engram Tables | `--ngram-placement disk` (`RowScale`) | N/A | N/A | YES (FP8 PLE / mapped) | N/A | N/A | N/A | YES | N/A |
| Multimodal Towers (Vision / Audio) | `max_enc_patches`, `max_audio_frames` | YES | YES | YES (ViT BF16) | YES | YES | YES (RADIO) | CORE (vis proc) | N/A |
| Runtime LoRA Adapters | `--lora` (`core/lora/lora.cpp`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) |

Notes on Section 1:
- `kv_stream_ok` (`--kv-resident`) applies only to sparse, block-addressed attention (`QSA`/`DSA`, `hyv4flash`, `qwen4*_exl3`). The dense `attn_paged` architectures report `kv_stream_ok = 0` (`N/A`).
- `qwen4moe_exl3` enters `exl3-2.4.1-r0.5.0` at `Beta / WIP` for `Qwen/Qwen4-35B-A3B` (`qwen4exp_exl3` and `qwen4_exl3` at `Early Preview`), live-verified on R9700 (`gfx1201`) against unmodified stock `stilldeadcode/radiance:2.4.1` with `Qwen/Qwen4-35B-A3B` EXL3-V3 K4 (TP1/TP2, native MTP and `RadixArk/Qwen4-35B-A3B-Dflash2` at `AL = 5.237`, lossless FP8 E4M3 PLE resident in RAM, QSA 5.8K needle, 27-block BF16 vision tower, and OpenAI tool calls).
- On `--draft-coupling on`, `qwen35_exl3` / `qwen35moe_exl3` (`DFlash1`), `gemma4_exl3` (`DFlash1` and assistant head), and `nemotronh_exl3` (`LiLiCorr`) return `RAD_E_UNSUPPORTED` because those drafters have no coupled walk in stock `v2.4.1`.

## 2. Kernel Plugin Parity (`exl3i`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`)

| Kernel Capability | Stock `v2.4.1` Reference | OOT Status | Notes |
|---|---|---|---|
| EXL3-V3 Dense (`mad`, 1/8 steps) | Standalone OOT (`exl3i` removed from stock `v2.5.0`) | YES | Includes AQ v7 (`EXL3I_IFACE_VERSION = 7`, 129-row A8/AQ threshold), KS slab verify (17..128 rows), opt-in `EXL3I_INT8_VERIFY=1`, `DEC_PREP` single-rotation decode, 0-spill `exl3i_mad_gemv_kernel`, and 0-spill `waves_per_eu(6, 6)` on `exl3i_a8_gemm_kernel` and all 11 `exl3i_a8_gemmd_kernel` specializations |
| EXL3-V3 MoE (`gate_up`, `down`, `up`) | Standalone OOT | YES | Extended with ungated `moe_exl3_up` (`relu2`), width-sharded TP2/TP4 experts, `sudot4` byte-sum `dot_run` + INT8 WMMA (`wmma_i32_16x16x16_iu8`) + empirical `auto` dispatch, `SideOps` (`shared_side`), `TH_LOAD_NT`, EXL3 shared experts |
| ABI 47 Chaining (`rad_kernel_chain`) | `libr4d` (`r4dchain`) | YES | Automated `tools/chain_scalar_audit_oot.py --check` in `verify_oot.sh` covers `exl3i`, `libr4d_hy4flash`, `libr4d_ricursive`, and `libr4d_qwen4moe` (`1,185` chained kernels, `0` bad) |
| EXL3 Token Embeddings & Rerank | `embed_exl3i`, `embed_tq`, `exl3i_rerank` | YES | Chained decode/verify forms, `vocab_off` supported for TP2/TP4 |
| Hy4 Disk-Backed `embed_lookup_q` | `libavx` (scalar scale only) | YES | OOT host row in `libr4d_hy4flash` adds per-row `RowScale` + `O_DIRECT` / `pread` without touching stock core |
| Minimal Kernel Footprint | `libr4d_ricursive` (5 ops / 7 kernel rows), `libr4d_qwen4moe` (`392 KB`, 1 op / 1 kernel row: `qsa_score_bf16_h16`) | YES | Stock `v2.5.0` `libr4d.so` now natively provides Qwen4-35B-A3B QSA (`h256/bs4/gqa4&8`) and DFlash2 (`h128/gqa8w`) attention, shrinking `libr4d_qwen4moe.so` by `93.7%` to `qsa_score_bf16_h16` only. `libr4d_ricursive` ships 4 Ricursive delta ops plus a chained vectorized `swiglu_clamped_bf16` override for stock `v2.5.0`. `libr4d_hy4flash` is pruned to 19 HIP units, 100 kernel rows, and 77 exact schemas (`0` orphan schemas), delegating all stock GEMM, MoE, AR, and sampler ops to stock `libr4d.so` and `libgeneric.so` |

## 3. Known Upstream Core Boundaries (Stock `v2.4.1`)

1. **Runtime LoRA on `exl3i_dense`:** Stock `core/lora/lora.cpp` binds `lora_shrink`/`lora_expand` only to `gemm_nt`, `gemm_nt_bias`, `gemm_nt_q`, and `gemm_nt_q_bias`. Plain BF16 projections (such as BF16 `shared_expert.down_proj` guarded by `rad_lora_source_targeted`) remain compatible, while LoRA directly on `exl3i_dense` weights requires an upstream `core/lora` update.
2. **Hy4 Vision Processor and Jinja `str.format()`:** Stock `v2.4.1` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 46 has no vision-processor plugin hook). Use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on unmodified stock `v2.4.1`.
3. **Hermes JSON-in-XML Tool Calls (`ricursive_exl3` / Ripple-65B):** Stock `v2.4.1` `core/text/chatfmt.cpp` does not yet support Hermes `TAG_WITH_JSON` (`<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`) in `RadChatFormat` or template auto-detection. `kRicursiveChatFormat` declares `<think>`/`</think>` reasoning tags cleanly; OpenAI `tools=[...]` support for Ripple-65B awaits upstream `core/text/chatfmt.cpp` Hermes JSON-in-tag support.
