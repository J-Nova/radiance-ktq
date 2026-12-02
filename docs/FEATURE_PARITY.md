# Stock Radiance v2.4.1 (ABI 46) Feature Parity Matrix

This document tracks feature parity between unmodified stock Radiance `v2.4.1` (Plugin ABI 46) and the out-of-tree plugins in `radiance-exl3-oot`.

Legend:
- `YES`: Supported and verified in the current OOT plugin.
- `R3`: Planned and tracked for `exl3-2.4.1-r3`.
- `CORE`: Requires upstream Radiance core support (no ABI 46 plugin hook in stock `v2.4.1`).
- `N/A`: Feature does not apply to this architecture.

## 1. Architecture Plugin Feature Parity

| Stock `v2.4.1` Feature | ABI 46 Hook / CLI Flag | `qwen35_exl3` | `qwen35moe_exl3` | `gemma4_exl3` | `bailing_exl3` | `nemotronh_exl3` | `hyv4flash` | `ricursive_exl3` (R3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tensor Parallelism (TP1/2/4) | `--tp 1\|2\|4` | YES | YES | YES | YES | YES | YES | YES |
| Multi-Instance Serving | `RAD_ARCH_MULTI_INSTANCE` | YES | YES | YES | YES | YES | YES | YES |
| Activation Arena Sizing | `shape_probe_ok` | YES | YES | YES | YES | YES | YES | YES |
| ABI 46 Kernel Chaining | `chain_pays = RAD_CHAIN_ALWAYS` | YES | YES | YES | YES | YES | YES | YES |
| KV Cache Quantization (`i8` / `i4r`) | `--kv-cache-dtype` | YES | YES | YES | YES | YES | YES (`i8`) | YES |
| KV Cache Streaming | `kv_stream_ok` (`--kv-resident`) | R3 | R3 | R3 | R3 | R3 | YES | R3 |
| Lossy TP All-Reduce Wire (`wht6`) | `--tp-wire wht6` (`geom_from`) | YES | YES | YES | YES | YES | YES | YES |
| KL Evaluation Mode (`max_out_rows`) | `RadBuildCtx::max_out_rows` | YES | YES | YES | YES | YES | YES | YES |
| Control Vectors (`HcProject`) | `control_vector_ok`, `--control-vector` | R3 | R3 | R3 | R3 | YES | YES | YES |
| GDN / SSM F16 State Cache | `state_f16_ok`, `--state-cache-dtype f16` | R3 | R3 | N/A | N/A | N/A | N/A | N/A |
| Weight Prefetch Control | `--weight-prefetch` (`pf_weight`) | R3 | R3 | YES | R3 | R3 | YES | R3 |
| Native Speculation (MTP / DFlash / DFly2) | `draft_depth`, `draft_depth_fixed` | YES | YES | YES | YES | YES | YES | YES |
| Coupled Draft Sampling | `--draft-coupling on` | YES | YES | YES | R3 | R3 | YES | YES |
| Short-Block Drafting Under Load | `--draft-short-from` | YES | YES | YES | N/A | N/A | YES | YES |
| Tree Verification (`draft_tree`) | `tree_pays`, `--draft-tree` | R3 | R3 | YES | N/A | N/A | N/A | R3 |
| EXL3 Rerank at TP2 / TP4 | `exl3i_rerank` (`vocab_off`) | R3 | R3 | N/A | N/A | N/A | N/A | YES |
| Disk-Backed N-gram / Engram Tables | `--ngram-placement disk` (`RowScale`) | N/A | N/A | N/A | N/A | N/A | R3 | N/A |
| Multimodal Towers (Vision / Audio) | `max_enc_patches`, `max_audio_frames` | YES | YES | YES | YES | N/A | CORE (vis proc) | N/A |
| Runtime LoRA Adapters | `--lora` (`core/lora/lora.cpp`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) | CORE (`exl3i`) |

## 2. Kernel Plugin Parity (`exl3i`, `libr4d_hy4flash`, `libr4d_ricursive`)

| Kernel Capability | Stock `v2.4.1` Reference | OOT Status | Notes |
|---|---|---|---|
| EXL3-V3 Dense (`mad`, 1/8 steps) | `plugin/exl3i` | YES | Includes AQ v6 (`exl3i_actq`), T2 prefill, A8 GEMM, byte-sum MAD GEMV |
| EXL3-V3 MoE (`gate_up`, `down`, `up`) | `plugin/exl3i` (`gate_up`/`down`) | YES | Extended with ungated `moe_exl3_up` (`relu2`), `TH_LOAD_NT`, EXL3 shared experts |
| ABI 46 Chaining (`rad_kernel_chain`) | `libr4d` (`r4dchain`) | YES | All 9 `exl3i` device rows chained (`M <= 64`, 0 waterfall loops, 0 spills, `332/332` audit PASS) |
| EXL3 Token Embeddings & Rerank | `embed_exl3i`, `embed_tq`, `exl3i_rerank` | YES | Chained decode/verify forms, `vocab_off` supported for TP2/TP4 |
| Hy4 Disk-Backed `embed_lookup_q` | `libavx` (scalar scale only) | R3 | Stock `libavx` reads only `sc[0]`; OOT host row adds per-row `RowScale` + `O_DIRECT`/`io_uring` |
| Minimal Kernel Footprint | `libr4d_ricursive` (~2k LOC) | R3 | `libr4d_hy4flash` currently duplicates 124 stock `libr4d` ops (114 MB); pruning planned in R3 |

## 3. Known Upstream Core Boundaries (Stock `v2.4.1`)

1. **Runtime LoRA on `exl3i_dense`:** Stock `core/lora/lora.cpp` binds `lora_shrink`/`lora_expand` only to `gemm_nt`, `gemm_nt_bias`, `gemm_nt_q`, and `gemm_nt_q_bias`. Plain BF16 projections (such as BF16 `shared_expert.down_proj` guarded by `rad_lora_source_targeted`) remain compatible, while LoRA directly on `exl3i_dense` weights requires an upstream `core/lora` update.
2. **Hy4 Vision Processor and Jinja `str.format()`:** Stock `v2.4.1` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 46 has no vision-processor plugin hook). Use `mm-max-patches: 0` and `override-chat-template: examples/hy4-chat-template.jinja` on unmodified stock `v2.4.1`.
