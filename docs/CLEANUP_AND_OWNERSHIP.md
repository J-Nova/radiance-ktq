# Legacy Debt Cleanup and Long-Term Ownership Plan

This document audits legacy baggage across `radiance-ktq` and defines the long-term maintenance plan for `ktqi`, shared MoE blocks, and architecture plugins.

## 1. `plugins/libr4d_hy4flash`: Pruning Duplicated Stock `libr4d.so` Units

### Historical Baseline (Measured on `v2.4.1`, before Phase A/B cleanup below)
- `plugins/libr4d_hy4flash/` contains **53 `.hip` files** (74,151 LOC) and produces a **114 MB** `libr4d_hy4flash.so`.
- Of its **160 registered ops**, **124 ops already exist in stock `libr4d.so`**.
- Only **36 ops** are unique to Hy4-flash:
  `ar_rmsnorm_ihc_junction`, `attn_kv_sink`, `cast_row_topk`, `dequant`, `dfly_sel`, `dsa_query_i8`, `engram_gate`, `engram_ids`, `engram_norm`, `gate_mul`, `gemm_nt_q_dual`, `grid_embed_sf`, `had_quant_act_fp8`, `hc_add`, `hc_cast_add`, `hc_cast_route`, `hy4_kv_store`, `hy4_kv_store_streamed`, `hy4_qsa_select`, `idx_pool_gated`, `idx_pool_gated_fp8`, `idx_pool_gated_i8`, `idx_score`, `ihc_post`, `ihc_pre`, `mla_attn_paged_sink`, `mla_attn_sel_sink`, `mla_expand_gate`, `mla_expand_gate_had_quant_i8g`, `mla_kv_split`, `mla_project_kv`, `mla_row_norm_rope_store`, `moe_gather_inv_i8g`, `qsa_work_pool_tail`, `rmsnorm_ihc_junction`, `swiglu_clamped_had_quant_i8g`.
- **12 `.hip` units were byte-for-byte identical to stock `libr4d` in the `v2.4.1` baseline:**
  `r4d_ar_gather_Nrank.hip`, `r4d_ar_ln_had_quant_i8.hip`, `r4d_ar_oneshot_2rank_wht6.hip`, `r4d_ar_oneshot_Nrank_exact.hip`, `r4d_ar_twoshot_Nrank_ti8.hip`, `r4d_gemm_bf16_nt_m16.hip`, `r4d_gemm_iqr_p1.hip`, `r4d_gemm_iqr_p2.hip`, `r4d_gemm_iqr_p3.hip`, `r4d_keyed.hip`, `r4d_prefetch.hip`, `r4d_sample_ngram_f32.hip`.
  Note: `r4d_keyed.hip` stays in the `libr4d_hy4flash` build intentionally and is no longer byte-identical to stock because it now carries the `rad_plugin_freed()` null guard added in PR #123.
- Large non-EXL3 units carried over from Code000's full fork (`r4d_moe_iqr.hip`, `r4d_gemm_iqr*.hip`, `r4d_gram_accum_fp8.hip`, `r4d_sample_*.hip`, standard `r4d_ar_*`) inflate build time and tarball size without serving any Hy4 EXL3-V3 op that stock `libr4d.so` does not already serve.

### Safe Cleanup Roadmap (Follows `plugins/libr4d_ricursive/` Pattern)
- **Hy4 config migration (completed in `exl3-2.4.1-r3.2`, updated for KTQ in `r0.6.0`):** `examples/hy4-flash-tp2.yaml`, `examples/hy4-flash-tp4.yaml`, `examples/README.md`, and `plugins/libr4d_hy4flash/README.md` specify `kernels: "libr4d_hy4flash,libr4d,libavx,ktqi,spechub"` (formerly `exl3i`).
1. **Phase A (completed, PR #14):** Removed 20 pure-stock `.hip` units (`53 -> 33` units, `-76` duplicate kernel rows, `-21` duplicate `kChained` entries, including `r4d_gemm_iqr*.hip`, `r4d_gemm_fp8a8.hip`, `r4d_gemm_fp8a16_nt_m1.hip`, `r4d_sample_*.hip`, `r4d_gram_accum_fp8.hip`, `r4d_glm.hip`, `r4d_encoder_bf16.hip`, `r4d_attn_dense_bf16.hip`, `r4d_attn_vit_h72_bf16.hip`, `r4d_gemm_bf16_nt_m16.hip`, `r4d_kv_resolve.hip`, `r4d_qsa_work_bf16.hip`, `r4d_qsa_tail_store_bf16.hip`, `r4d_prefetch.hip`, `r4d_idx_util.hip`). Unstripped `libr4d_hy4flash.so` dropped from `181 MB` to `60 MB` (`56 MB` stripped, `17.50 MiB` gzipped; `-66.9%`).
2. **Phase B (completed on `v2.4.1`, `exl3-2.4.1-r0.4.0` / Issue #8):** Removed 15 more stock `.hip` units (`r4d_hc_bf16`, `r4d_fused_quant_fp8`, `r4d_moe`, `r4d_moe_iqr`, `r4d_gemm_bf16_nt_m64`, `r4d_gemm_bf16_nt_tiled`, `r4d_rmsnorm_quant_i8`, and the 8 stock `r4d_ar_*` units), extracted `moe_gather_inv_i8g` into a focused 195-line `r4d_moe_gather_i8g.hip` (`89 KB` `.o`), trimmed `r4d_ar_entry.hip` to serve only 2-rank and 4-rank `ar_rmsnorm_ihc_junction`, and pruned `r4d_rows.cpp` to 97 kernel rows and 72 exact schemas on `v2.4.1` (`19` `.hip` units, `29 MB` unstripped, `9.16 MiB` gzipped).
3. **Phase C (completed on `v2.9.0`, PR #265 / Issue #253):** Stripped all 78 remaining stock `v2.9.0` duplicate rows, 10 dead HIP units (`r4d_vit_bf16.hip`, `r4d_mla_sink.hip`, `r4d_engram_bf16.hip`, `r4d_ihc_bf16.hip`, `r4d_dfly.hip`, etc.), and 4 unused host files. `libr4d_hy4flash.so` now ships **12 op schemas / 19 kernel rows** across **9 HIP units** (`11 MiB` uncompressed, `-77%` vs Phase B), with `0` stock overrides, `0` VGPR spills, `0` schema disagreements, and full `libr4d_hy4flash_host_test` + `libr4d_hy4flash_claim_test` + `libr4d_hy4flash_gpu_test` coverage. Stock `v2.9.0` `libr4d.so`, `libgeneric.so`, and `libavx.so` serve all remaining Hy4 ops natively.

## 2. `plugins/hyv4flash_ktq` -> Clean KTQ-Native `hyv4flash` Ownership

### Current State
- `plugins/hyv4flash_ktq` now strips fork-only leftovers: `hyv4flash_calib.h` and calibration hooks, dead routed-expert `kArmE4M3` / `kArmI8` / `expert_iqr` paths, dead `eg_pf` host prefetch arena buffers, and unreachable `s.kv_i8` branches are removed.
- RAII `ProbeReset` cleanup for `probe_model` and rank/slot/null bounds guards in `step()` and `pass_key()` are in place, backed by the new `hyv4flash_test` unit suite and expanded `hyv4flash_claim_test` assertions.
- `(hyv4flash, "")` registration and all live `hy4-flash-exl3-v3-m*.rad` (and new KTQ) weight paths remain intact: trunk linears (`u5` trellis, `i8`, `bf16`), Engram tables (`fp8_e4m3`), DFly2 (`IQ8R`), and routed KTQ/EXL3-V3 MoE experts (`ktqi` / `MoeQKTQ`).

### Ownership Plan
1. Keep `(hyv4flash, "")` compatibility on stock `v2.9.0` while stock core has no built-in `hyv4flash` architecture plugin, so all existing `hy4-flash-exl3-v3-*.rad` and new KTQ containers continue to load without changes.
2. Once upstream Radiance merges stock `hyv4flash` (BF16/IQR/FP8), register our plugin specifically as `(hyv4flash, ktq)` so stock BF16/IQR and OOT KTQ coexist cleanly without shadowing.
3. Migrate remaining trunk (`u5`/`i8`) and DFly2 (`IQ8R`) paths only after a new model format cut explicitly replaces existing `hy4-flash-exl3-v3-m*.rad` weights.

## 3. Long-Term Ownership of `plugins/ktqi` and Shared MoEs (`common/ktq_arch`)

Because `ktqi` (`mad` codebook, 1/8-step fractional rates, AQ v10, MoE `gate_up`/`down`/`up`/`down_gather`/`_mod4`, ABI 50 `plugin-options:` and kernel chaining) is our long-term core asset:
1. **Single source of truth for MoE blocks:** All six routed KTQ MoE architectures (`qwen35_ktq`, `qwen4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash`, and `gemma4_ktq`) share `common/ktq_arch/ktqi_moe_bank.h` (probing, width-sharded TP2/TP4 and EP parity-table declaration, and issue), `common/ktq_arch/rad_block_moe_q_ktq.h`, and `common/ktq_arch/ktq_dense_op.h`, with `SideOps` overlap on parallel dense/shared arms.
2. **Mandatory ABI 50 Chaining Gate:** Every `ktqi` and custom kernel change MUST pass `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check` (`0` scalar loads after chain acquire) wired directly into `tools/verify_oot.sh`, plus `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`0` VGPR spills, `0` private scratch, `0` waterfall loops), and host and GPU ctests before merge.
3. **Zero Silent Test Gaps:** `plugins/ktqquant/tests/ktqquant_test.cpp` uses `mkdtemp`, all 8 architecture plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash`, `ricursive_ktq`, `deepseek41_ktq`) assert `rad_arch_probe()` capability fields and ABI 50 claims in their host `dlopen` claim tests, all 5 `libr4d_*` delta plugins ship host, claim, and GPU tests, and `tools/tests/test_*.py` runs via `ctest -L host` in `tools/verify_oot.sh`.

## 4. Upstream Sync Points

Each derived plugin and shared helper tracks the stock Radiance release and upstream foundation listed below (synced to **Radiance `v2.9.0`, Plugin ABI 50**):

| Component | Upstream Origin | Base Sync Revision | Notes |
|---|---|---|---|
| `common/r4d_chain.h` | `StillDeadcode/radiance` (`kernels/libr4d/r4d_chain.h`) | `v2.9.0` (ABI 50) | Single shared chain header included by `libr4d_hy4flash`, `libr4d_qwen4moe`, and `libr4d_ricursive` |
| `common/ktq_arch/` | `StillDeadcode/radiance` (`arch/common/`), `Dyluhn/radiance-exl3` | `v2.9.0` (ABI 50) | Shared KTQ dense, MoE, fusion, and DFlash2 block helpers |
| `common/ktqimport/` | `turboderp/exllamav3` (spec), `Dyluhn/radiance-exl3` | `v2.9.0` (ABI 50) | C99 reference oracle (`-ffp-contract=off`), `ktqi` ABI v10, MoE ABI v7 |
| `plugins/ktqi/` | `StillDeadcode/radiance` (`mad`/`iqr`), `Hero422/rad-exl3-mix`, `Dyluhn/radiance-exl3` | `v2.9.0` (ABI 50) | Core KTQ dense, MoE, rerank, and embedding kernels; ABI 50 `plugin-options:` |
| `plugins/ktqquant/` | `Hero422/rad-exl3-mix`, `StillDeadcode/radiance` (`quant/`) | `v2.9.0` (ABI 50) | `ktqi` (and legacy `exl3i`) container importer and recipes |
| `plugins/qwen35_ktq/` | `StillDeadcode/radiance` (`arch/qwen35`, `arch/qwen35moe`) | `v2.9.0` (ABI 50) | Multi-claim Qwen 3.5/3.6/3.8 dense and legacy MoE |
| `plugins/qwen4_ktq/`, `plugins/libr4d_qwen4moe/`, `plugins/libr4d_qwen4_prefill/` | `StillDeadcode/radiance` (`arch/qwen4*`, `kernels/libr4d/`) | `v2.9.0` (ABI 50) | Multi-claim Qwen 4 + pure OOT delta/prefill kernels |
| `plugins/gemma4_ktq/` | `StillDeadcode/radiance` (`arch/gemma4_bf16`) | `v2.9.0` (ABI 50) | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE |
| `plugins/bailing_ktq/`, `plugins/libr4d_bailing/` | `StillDeadcode/radiance` (`arch/bailing_hybrid`, `kernels/libr4d/`) | `v2.9.0` (ABI 50) | Ling / Bailing hybrid KDA + MLA + MoE + WMMA MLA expand |
| `plugins/nemotronh_ktq/` | `StillDeadcode/radiance` (`arch/nemotronh`) | `v2.9.0` (ABI 50) | Nemotron-H Mamba-2 + Latent MoE + NoPE Attention |
| `plugins/hyv4flash_ktq/`, `plugins/libr4d_hy4flash/` | `Code000-211/RadianceHy4Flash`, `StillDeadcode/radiance` (`kernels/libr4d/`) | `v2.9.0` (ABI 50) | Hy4-flash arch + pruned 12-op / 19-row OOT delta plugin |
| `plugins/ricursive_ktq/`, `plugins/libr4d_ricursive/` | `StillDeadcode/radiance` (`arch/common/`, `kernels/libr4d/`) | `v2.9.0` (ABI 50) | Ripple-65B-Preview arch + 8-op / 10-row delta plugin |
| `plugins/deepseek41_ktq/` | `StillDeadcode/radiance` (`arch/deepseek41`), `ggml` (MIT) | `v2.9.0` (ABI 50) | Community DeepSeek-V4.1-Flash KTQ arch plugin (`_mod4` ETP, mixed GGUF + KTQ) |
