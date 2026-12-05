# Legacy Debt Cleanup and Long-Term Ownership Plan

This document audits legacy baggage across `radiance-ktq-oot` (`radiance-exl3-oot`) and defines the long-term maintenance plan for `ktqi`, shared MoE blocks, and architecture plugins.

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
2. **Phase B (completed on `v2.4.1`, `exl3-2.4.1-r0.4.0` / Issue #8):** Removed 15 more stock `.hip` units (`r4d_hc_bf16`, `r4d_fused_quant_fp8`, `r4d_moe`, `r4d_moe_iqr`, `r4d_gemm_bf16_nt_m64`, `r4d_gemm_bf16_nt_tiled`, `r4d_rmsnorm_quant_i8`, and the 8 stock `r4d_ar_*` units), extracted `moe_gather_inv_i8g` into a focused 195-line `r4d_moe_gather_i8g.hip` (`89 KB` `.o`), trimmed `r4d_ar_entry.hip` to serve only 2-rank and 4-rank `ar_rmsnorm_ihc_junction`, and pruned `r4d_rows.cpp` to 97 kernel rows and 72 exact schemas on `v2.4.1` (`0` orphan schemas; see `docs/FEATURE_PARITY.md` for current `v2.5.0` counts). `libr4d_hy4flash.so` dropped to `19` `.hip` units and **`29 MB` unstripped (`25 MB` stripped, `9.16 MiB` gzipped; `-83.7%` vs `181 MB`)**, verified with `27/27` host ctests, `chain_scalar_audit_oot.py <build-dir> <out-dir> --check` (`987` chained kernels, `0` bad), `rad-schemas` (`44` shared ops, `0` disagree), and `7/7` bit-exact TP2 greedy parity at speed parity (`146.3 t/s` warm `c1`, `397.2 t/s` `c8`) on `hy4-flash-exl3-v3-m350.rad`.

## 2. `plugins/hyv4flash_ktq` -> Clean KTQ-Native `hyv4flash` Ownership

### Current State
- `plugins/hyv4flash_ktq` now strips fork-only leftovers: `hyv4flash_calib.h` and calibration hooks, dead routed-expert `kArmE4M3` / `kArmI8` / `expert_iqr` paths, dead `eg_pf` host prefetch arena buffers, and unreachable `s.kv_i8` branches are removed.
- RAII `ProbeReset` cleanup for `probe_model` and rank/slot/null bounds guards in `step()` and `pass_key()` are in place, backed by the new `hyv4flash_test` unit suite and expanded `hyv4flash_claim_test` assertions.
- `(hyv4flash, "")` registration and all live `hy4-flash-exl3-v3-m*.rad` (and new KTQ) weight paths remain intact: trunk linears (`u5` trellis, `i8`, `bf16`), Engram tables (`fp8_e4m3`), DFly2 (`IQ8R`), and routed KTQ/EXL3-V3 MoE experts (`ktqi` / `MoeQKTQ`).

### Ownership Plan
1. Keep `(hyv4flash, "")` compatibility on stock `v2.5.0` while stock core has no built-in `hyv4flash`, so all existing `hy4-flash-exl3-v3-*.rad` and new KTQ containers continue to load without changes.
2. Once upstream Radiance merges stock `hyv4flash` (BF16/IQR/FP8), register our plugin specifically as `(hyv4flash, ktq)` so stock BF16/IQR and OOT KTQ coexist cleanly without shadowing.
3. Migrate remaining trunk (`u5`/`i8`) and DFly2 (`IQ8R`) paths only after a new model format cut explicitly replaces existing `hy4-flash-exl3-v3-m*.rad` weights.

## 3. Long-Term Ownership of `plugins/ktqi` and Shared MoEs (`common/ktq_arch`)

Because `ktqi` (`mad` codebook, 1/8-step fractional rates, AQ v7, MoE `gate_up`/`down`/`up`, ABI 47 kernel chaining) is our long-term core asset:
1. **Single source of truth for MoE blocks:** All six routed KTQ MoE architectures (`qwen35_ktq`, `qwen4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash`, and `gemma4_ktq`) share `common/ktq_arch/ktqi_moe_bank.h` (probing, width-sharded TP2/TP4 and EP parity-table declaration, and issue), `common/ktq_arch/rad_block_moe_q_ktq.h`, and `common/ktq_arch/ktq_dense_op.h`, with `SideOps` overlap on parallel dense/shared arms.
2. **Mandatory ABI 47 Chaining Gate:** Every `ktqi` and custom kernel change MUST pass `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check` (`0` scalar loads after chain acquire) wired directly into `tools/verify_oot.sh`, plus separate compiler/ELF verification for `0` VGPR spills and `0` new `v_cmpx_eq_u64` waterfall loops, and host and GPU ctests before merge.
3. **Zero Silent Test Gaps:** `plugins/ktqquant/tests/ktqquant_test.cpp` uses `mkdtemp` (legacy `tmpnam` removed), all 7 architecture plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `hyv4flash`, `ricursive_ktq`) assert `rad_arch_probe()` capability fields and ABI 47 claims in their host `dlopen` claim tests, `hyv4flash_test` covers `hyv4flash` end-to-end host paths, and `tools/tests/test_*.py` runs via `ctest -L host` in `tools/verify_oot.sh`.
