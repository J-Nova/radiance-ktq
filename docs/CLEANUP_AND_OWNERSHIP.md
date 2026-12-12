# Legacy Debt Cleanup and Ownership Plan

This document tracks legacy cleanup milestones and long-term ownership across `radiance-ktq`.

## 1. `plugins/libr4d_hy4flash` Delta Pruning (Completed)

`libr4d_hy4flash.so` started as a full fork carry-over of `libr4d.so` and was pruned in three phases to a pure OOT delta plugin:

| Phase | HIP Units | Kernel Rows | Uncompressed Size | Key Change |
|---|---:|---:|---:|---|
| Baseline (`v2.4.1`) | 53 | 160 | 181 MB | Contained 124 stock `libr4d.so` duplicates |
| Phase A (PR #14) | 33 | 84 | 60 MB | Removed 20 pure-stock units (`iqr`, `fp8`, `sample`, `encoder`) |
| Phase B (`r0.4.0`) | 19 | 97 | 29 MB | Removed 15 more stock units; isolated `moe_gather_inv_i8g` and `ar_rmsnorm_ihc_junction` |
| Phase C (`v2.9.0`, PR #265) | 9 | 19 | 11 MB | Stripped all 78 remaining stock duplicates; `0` stock overrides, `0` spills, `0` schema disagreements |

Stock `v2.9.0` `libr4d.so`, `libgeneric.so`, and `libavx.so` serve all remaining Hy4-flash ops natively.

## 2. `plugins/hyv4flash_ktq` Ownership

- Fork-only calibration hooks and dead `kArmE4M3` / `kArmI8` / `expert_iqr` / `eg_pf` paths are removed.
- `hyv4flash.so` keeps `("hyv4flash", "")` while stock `v2.9.0` has no built-in `hyv4flash` plugin, so existing `hy4-flash-exl3-v3-*.rad` and new KTQ containers load unchanged.
- If upstream Radiance adds a stock `hyv4flash` plugin, switch registration to `("hyv4flash", "ktq")` so stock and KTQ coexist without shadowing.

## 3. Core `ktqi` and Shared Architecture Ownership

1. **Single source of truth for MoE blocks:** All routed KTQ MoE plugins share `common/ktq_arch/ktqi_moe_bank.h`, `rad_block_moe_q_ktq.h`, and `ktq_dense_op.h`, with `SideOps` overlap and optional protected BF16 outlier experts.
2. **Mandatory ABI 50 GPU gates:** Every HIP kernel change must pass `tools/chain_scalar_audit_oot.py --check` (`0` violations), `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`0` spills/scratch/waterfalls), and host/GPU CTests.
3. **Full test coverage:** All 8 architecture plugins verify `rad_arch_probe()` and ABI 50 claims in `dlopen` claim tests. All 5 `libr4d_*` delta plugins ship host, claim, and GPU tests. `tools/tests/test_*.py` runs via `ctest -L host`.

## 4. Upstream Sync Points (`v2.9.0`, Plugin ABI 50)

| Component | Upstream Origin | Base Sync | Notes |
|---|---|---|---|
| `common/r4d_chain.h` | `StillDeadcode/radiance` (`kernels/libr4d/r4d_chain.h`) | `v2.9.0` | Shared chain header for `libr4d_*` plugins |
| `common/ktq_arch/` | `StillDeadcode/radiance` (`arch/common/`), `Dyluhn/radiance-exl3` | `v2.9.0` | Shared KTQ dense, MoE, fusion, and DFlash2 helpers |
| `common/ktqimport/` | `turboderp/exllamav3` (spec), `Dyluhn/radiance-exl3` | `v2.9.0` | C99 reference oracle (`-ffp-contract=off`), `ktqi` ABI v10, MoE ABI v7 |
| `plugins/ktqi/` | `StillDeadcode/radiance` (`mad`/`iqr`), `Hero422/rad-exl3-mix`, `Dyluhn/radiance-exl3` | `v2.9.0` | Dense, MoE, rerank, and embedding kernels; ABI 50 `plugin-options:` |
| `plugins/ktqquant/` | `Hero422/rad-exl3-mix`, `StillDeadcode/radiance` (`quant/`) | `v2.9.0` | `ktqi` / legacy `exl3i` importer and recipes |
| `plugins/qwen35_ktq/` | `StillDeadcode/radiance` (`arch/qwen35`, `arch/qwen35moe`) | `v2.9.0` | Multi-claim Qwen 3.5-3.8 dense and legacy MoE |
| `plugins/qwen4_ktq/`, `libr4d_qwen4moe/`, `libr4d_qwen4_prefill/` | `StillDeadcode/radiance` (`arch/qwen4*`, `kernels/libr4d/`) | `v2.9.0` | Multi-claim Qwen 4 and pure OOT delta/prefill kernels |
| `plugins/gemma4_ktq/` | `StillDeadcode/radiance` (`arch/gemma4_bf16`) | `v2.9.0` | Gemma 4 dense, E2B/E4B, MedGemma 2, and 26B-A4B MoE |
| `plugins/bailing_ktq/`, `libr4d_bailing/` | `StillDeadcode/radiance` (`arch/bailing_hybrid`, `kernels/libr4d/`) | `v2.9.0` | Ling / Bailing hybrid KDA + MLA + MoE + WMMA MLA expand |
| `plugins/nemotronh_ktq/` | `StillDeadcode/radiance` (`arch/nemotronh`) | `v2.9.0` | Nemotron-H Mamba-2 + Latent MoE + NoPE Attention |
| `plugins/hyv4flash_ktq/`, `libr4d_hy4flash/` | `Code000-211/RadianceHy4Flash`, `StillDeadcode/radiance` | `v2.9.0` | Hy4-flash arch and pruned 12-op / 19-row delta plugin |
| `plugins/ricursive_ktq/`, `libr4d_ricursive/` | `StillDeadcode/radiance` (`arch/common/`, `kernels/libr4d/`) | `v2.9.0` | Ripple-65B arch and 8-op / 10-row delta plugin |
| `plugins/deepseek41_ktq/` | `StillDeadcode/radiance` (`arch/deepseek41`), `ggml` (MIT) | `v2.9.0` | Community DeepSeek-V4.1-Flash KTQ (`_mod4` ETP, mixed GGUF + KTQ) |
