# Changelog

All notable changes to `radiance-ktq` are documented in this file.

## ktq-2.14.0-r0.7.20 (2027-01-01)

> **Drop-in performance, VRAM, and feature upgrade for `stilldeadcode/radiance:2.14.0` (Plugin ABI 54):** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Replace your plugin folder or tarball and restart. Note: the Hy4 architecture plugin was renamed from `hyv4flash.so` to `hyv4flash_ktq.so` to avoid shadowing built-in Hy4 plugins in upcoming Radiance releases; if updating an existing plugin folder in place, remove the old `architectures/hyv4flash.so`. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Faster and leaner NemoChonk Flash-422B and Nano serving:** Balances multi-card expert projections more evenly, reuses per-layer temporary buffers to free VRAM on every card, speeds up HEPH and MXFP4 expert execution, and improves prefill expert prefetching and kernel chaining.
- **Control vector support for Muse Glimmer:** Enables Radiance control vectors on Muse Glimmer models, including per-request toggling on a single running server while keeping full multi-card prompt speed on unsteered requests.
- **Faster Muse Glimmer prompt and two-card serving:** Widens gated attention fusion for longer prompts, improves two-card collective memory staging, and keeps paired projection chaining in its fastest batch range.
- **Compact int8 vision tower support for Qwen 3.5:** Adds serving support for weight-only int8 vision towers on Qwen 3.5 models.
- **Hy4 plugin rename and fleet stability hardening:** Renames the Hy4 architecture plugin so it will not shadow built-in Radiance plugins, adds numerical overflow guards across shared quantization helpers, and updates the model catalog and Flash-422B serving configs.

### Added

- **Control vector support for `museglimmer_ktq` (PR #788, Closes #782):**
  - Advertises `control_vector_ok = 1` in `rad_arch_probe`, wires per-layer `HcProject` (`projection_on` mask, `cvec_row_gates`, and `l.proj.step()`), disables inter-layer FFN-to-next-Attention sandwich fusion on steered layers and FV-A3 row elision when the last layer is steered, and falls back from 2-lane TP prefill overlap to serial execution when `control_vector` or PID token gating is active while keeping overlap enabled on unsteered requests. Added `test_control_vector()` and `museglimmer_ktq_claim_test` checks.
- **Weight-only int8 vision tower support for `qwen35_ktq` and `ktqi` (PR #773, backported in PR #787, `@Hero422`):**
  - Added `ktq_gemm_nt_w8_bias` (`plugins/ktqi/gemm_w8_bias.{h,cpp,hip}` + `gemm_w8_bias_gpu_test`) and `plugins/qwen35_ktq/rad_block_vit_ktq.h` to serve weight-only int8 vision tower linears cleanly.
- **Wave 4 Option-A model catalog and Flash-422B TP4 serving configs (PR #761, PR #767):**
  - Updated `model-catalog.json` and `README.md` with Wave 4 Option-A dense models and refreshed `examples/nemochonk-flash-422b-tp4-*.yaml` serving presets.
- **Dual-repo `vendored_headers` tracking in `tools/upstream_watch.py` (PR #771):**
  - Added `source: core|community` support in `radiance-target.json` and `--community-dir` / `RADIANCE_COMMUNITY_*` overrides in `tools/upstream_watch.py` ahead of Radiance's Core/Community repository split.

### Performance

- **TP2/TP4 `ktqi` `fc2` sharding and per-layer transient wire reuse in `nemochonk_ktq` and `ktqi` (PR #778, backported in PR #787):**
  - Shards TP2/TP4 `ktqi` `fc2` expert work across ranks (`1.72x-2.74x` faster on `fc2`) and reuses per-layer transient wires (`+3.5..6.9 GiB/card` VRAM headroom on Flash-422B).
- **Flash-422B `ktqi_heph` and `MXFP4` crossover optimizations (PR #781, PR #785, backported in PR #787):**
  - Improved Flash-422B `ktqi_heph` throughput (`+19.1%` at `M=128`), fixed the `MXFP4` `M=16` decode/prefill crossover in `libr4d_nemochonk`, added `heph_moe_bank_test`, and raised `ktqi_heph_gpu_test` CTest timeout to `1200s` for the expanded Flash-422B test matrix.
- **NemoChonk mixer-window expert prefetch (ML5-3) and chained GDP prep+scan (ML5-2) (PR #776, backported in PR #787, `@goodman-b`):**
  - Added mixer-window expert prefetching and chained GDP prep+scan in `nemochonk_ktq` and `libr4d_nemochonk`, verified on Flash-422B TP4 and Nano TP2.
- **Muse Glimmer TP2 P2P MALL staging, `q_len <= 256` gated attention, and `M <= 64` pair chaining (PR #762, PR #777, backported in PR #787, `@goodman-b`):**
  - Staged TP2 P2P AR peer reads in MALL (`RADIANCE_MUSE_TP2_MALL`) in `libr4d_museglimmer`, lifted `muse_attn_paged_gate[_rot]` `q_len` cap from `64` to `256`, and pinned `ktqi_dense_pair` AQL-chaining to `M <= 64`.

### Fixed

- **Hardened NemoChonk dual-lane `T >= 256`, `wht6` VOPD, and bounds checks (PR #779, backported in PR #787):**
  - Tightened dual-lane thresholds (`T >= dual_lane_min_t`), fixed `wht6` VOPD emission (`radisa` 0 warnings), and hardened bounds checks across `nemochonk_ktq`, `libr4d_nemochonk`, and `ktqi`.
- **Guarded subnormal `1/sc` overflow and deduplicated `kR4dChainMaxRows` (PR #780, PR #783, backported in PR #787):**
  - Added `isfinite(inv)` NaN guards in `r4d_q8.h` and `plugins/libr4d_hy4flash/r4d_row_i8.h`, added `r4d_chain_rows_ok` row-cap checks in `common/r4d_chain.h`, and removed duplicate `kR4dChainMaxRows` definitions across plugin headers.
- **Avoided shadowing built-in `hyv4flash.so` (PR #768, backported in PR #787, `@goodman-b`):**
  - Renamed the OOT Hy4 architecture plugin from `hyv4flash.so` to `hyv4flash_ktq.so` and restricted claims to `ktq` and `exl3` so unmodified stock/community `hyv4flash.so` is never shadowed.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201;gfx12-generic`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `60/60` host CTests + `114/114` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors) and `rad-schemas` (`445` ops, `0` disagree).
  - `tools/spill_audit_oot.py`: `15,305` kernels across `152` binaries, `0` spills, `0` private scratch.
  - `tools/chain_scalar_audit_oot.py --check` (`3,477` chained kernels, `0` Rule-1, `0` Rule-2 violations) and `tools/radisa_audit_oot.py --strict` (`11/11` binaries, `89` unique ELF objects, `7,597` kernels, `33,998,529/33,998,529` instructions decoded, `0` errors, `0` warnings, `0` incomplete).
  - Live `gfx1201` GPU CTests on R9700 (`DMESG_AMDGPU_DELTA=0`): `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_heph_gpu_test` (`729s`, 100% PASS), `gemm_w8_bias_gpu_test`, `libr4d_hy4flash_gpu_test`, `libr4d_museglimmer_gpu_test`, and `libr4d_nemochonk_gpu_test` ALL PASS.
  - Docker packaging smoke (`tools/smoke_docker_oot.sh --tarball`): `bind-tarball` and `overlay-tarball` PASS under default uid and `--user 1000:1000`.

### Contributors
Thank you to everyone who contributed code, audits, bug reports, and testing for this release:

- **[@goodman-b](https://git.stilldeadco.de/goodman-b)**: Contributed two-card MALL collective staging for Muse Glimmer (#762), the Hy4 plugin rename to avoid shadowing built-in plugins (#768), NemoChonk mixer-window expert prefetch and chained GDP execution (#776), and wider Muse Glimmer gated attention and paired projection chaining (#777).
- **[@Hero422](https://codeberg.org/Hero422)**: Contributed weight-only int8 vision tower support for Qwen 3.5 (#773) and led the RDNA 4 silicon address-flip investigation tracked alongside NemoChonk hardening (#672, #748).
- **[@keptn42](https://codeberg.org/keptn42)**: Implemented multi-card NemoChonk expert sharding and wire reuse (#778), Flash-422B HEPH and MXFP4 crossover optimizations (#781, #785), NemoChonk dual-lane and `wht6` hardening (#779), quantization overflow guards and header cleanup (#780, #783), Muse Glimmer control vector support (#788, Closes #782), Wave 4 catalog and Flash-422B serving configs (#761, #767), dual-repo header watch tooling (#771), and verified and packaged `ktq-2.14.0-r0.7.20` (#787).
- **[@vishnudasvr07](https://git.stilldeadco.de/vishnudasvr07)**: Reported missing control vector support in the Muse Glimmer KTQ plugin and pointed to the matching upstream support (#782).
- **[@Hudendudel](https://git.stilldeadco.de/Hudendudel)**: Reported NemoChonk `m382` TP2 memory fault logs used to track and verify the `r0.7.18` to `r0.7.20` NemoChonk hardening (#748).

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.14.0-r0.7.19...ktq-2.14.0-r0.7.20

## ktq-2.14.0-r0.7.19 (2026-12-31)

> **Drop-in stability and multi-card upgrade for `stilldeadcode/radiance:2.14.0` (Plugin ABI 54):** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Hardened NemoChonk stability and correctness:** Fixes a multi-request prompt corruption race in NemoChonk linear attention, closes a dual-lane buffer marking gap in sparse attention, and eliminates remaining address-carry failure paths across NemoChonk prefill and decode kernels.
- **Faster fused attention projections for Muse Glimmer:** Combines paired attention weight projections during decode and short prompt batches on lossless dense containers to reduce GPU launch overhead while staying within RDNA 4 stability limits.
- **Smoother four-card serving for Muse Glimmer and NemoChonk:** Widens single-step four-card collective communication for Muse Glimmer speculative verification and keeps NemoChonk four-card execution graphs consistent across batch sizes.
- **Lossless four-card HEPH container repacking:** Adds a standalone repacking tool that converts existing HEPH expert containers between two-card and four-card width layouts without re-quantizing.

### Added

- **Lossless HEPH segment repacker `tools/heph_repack_seg.py` (PR #742, `@goodman-b`):**
  - Repacks existing `ktqi_heph` containers losslessly between `e2s2048` and `e2s1024` segment geometries for TP4 width-split serving without re-quantizing (`tools/tests/test_heph_repack_seg.py`, `2/2` PASS).

### Performance

- **Fused `cub` Q+GATE and K+V pair GEMM kernels up to `M=128` in `ktqi` and `museglimmer_ktq` (PR #718, `@goodman-b`):**
  - Added `ktqi_gemm_nt_pair` across three parallel HIP translation units (`ktqi_nt_cub_pair_{same,mix0,mix1}.hip` + `ktqi_nt_cub_pair.hip.h`) with a compact `464 B` COv5 kernarg footprint (`KtqiCubPairArgs = 200 B`, guarded by `static_assert`), 1D flattened launch grids, `amdgpu_waves_per_eu(8, 8)` (`MAX_VGPR=144 <= 192`, `0` spills/scratch/waterfalls/`ttmp7`), and explicit post-`r4d_chain_wait()` `address_space(4)` loads (`96/96` chained pair kernels keep `s_dcache_inv`, `0` Rule-1/Rule-2 violations).
  - Wired optional `op_q_gate` and `op_k_v` dispatch (`RAD_OP_OPT`, sizing-declare invariant, runtime kill-switch `RADIANCE_MUSE_QG_PAIR=0`) in `museglimmer_ktq.cpp` with chain-safe fallback to individual `ktqi_launch_nt_cub` launches for uncovered rate pairs.
- **Widened TP4 one-shot P2P sandwich all-reduce to `M <= 16` in `libr4d_museglimmer.so` (PR #746, `@goodman-b`):**
  - Extended the single-step TP4 P2P sandwich AR launch gate in `plugins/libr4d_museglimmer/` to cover `M <= 16` DFlash-2 verify batches with zero TP1/TP2 diff.

### Fixed

- **Fixed cross-wave LDS WAR race in `nemo_gdp_scan3_body` `HALVES == 1` (PR #754, Closes #751, Ref #672):**
  - Added the missing post-Phase-3 `if constexpr (HALVES == 1) lds_barrier();` in `plugins/libr4d_nemochonk/r4d_gdp_scan3.h` so faster waves cannot overwrite `sm.kr` in the next loop iteration while lagging waves still read it during multi-sequence prefill (`N >= 2, T > 21`), plus a multi-sequence `HALVES == 1` GPU regression test (`Part B3`) in `libr4d_nemochonk_gpu_test.hip`.
- **Marked SDSA Lane-1 exchange buffers concurrent and tracked mixed-quant route buffers in `nemochonk_ktq` (PR #755, Closes #752, Ref #672):**
  - Registered the six SDSA row-sharded `q_ahead` / `o_beside` transient buffers (`w.qkv`, `w.q_sh`, `w.o_sh_q8`, `w.o_sh_s8`, `w.attn.q8`, `w.attn.s8`) with `rad_buf_concurrent` (`Ctx::lane1_` Rule 3 compliance) and extended `l1_uses_route_q8`, `l1_uses_lat_fp8`, and `l1_uses_route_inv` to cover SDSA+MoE layers in `nemochonk_ktq.cpp` with unit test coverage in `nemochonk_ktq_test.cpp`.
- **Eliminated remaining LSR 64-bit VGPR pointer-carry loops in `libr4d_nemochonk.so` (PR #756, Closes #753, Ref #672, #739, #748):**
  - Extended SGPR-base + 32-bit `uint32_t voff` addressing with `< 4 GiB` launcher guards to `nemo_gemm_8a8_prefill_body` (`RADIANCE_NEMO_I8PREFILL`), `nemo_saload`, `bload`, `sbload` in `r4d_gemm_i8a8_nemo.hip`, and the `BT=128` tile loop in `r4d_ple_conv_w4_bf16.hip` (`0` remaining 64-bit VGPR global loads inside inner K-loops; `nemo_gemm_8a8_prefill_kernel` `v64` `210 -> 24`, `nemo_gemm_i8_kpar2_dyn_kernel` `v64` `2,594 -> 300`).
- **Fixed `ktqi_nt_pair_scratch` non-16 `M > 16` scratch sizing and K-split test parity (PR #759, Closes #758, Ref #718):**
  - Fixed K-split partial-sum scratch sizing in `plugins/ktqi/nt.c` for non-multiple-of-16 `M > 16` batches (such as `M = 33`), added a host regression test in `ktqi_twopass_host_test.c`, and updated `test_nt_pair()` in `test_twopass.hip` to verify bit-exact parity at pinned equal K-split (`1, 2`) and `<= 1` BF16 ULP under auto `ks_slices` (`0`).
- **Preserved TP4 `WideWrite` and TBO op-graph invariance across sizing declare in `nemochonk_ktq` (PR #744, `@goodman-b`):**
  - Kept TP4 `n=3072` `nrank` claim coverage and `max_tok`-invariant sizing declarations consistent in `nemochonk_ktq` with zero TP1/TP2 diff.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` host CTests + `112/112` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors) and `rad-schemas` (`445` ops, `0` disagree).
  - `tools/spill_audit_oot.py --check --check-scratch --check-waterfall --max-vgpr 192 --check-ttmp7`: `0` spills, `0` private scratch, `0` over-192 VGPRs, `0` waterfalls, and `0` `ttmp7` across all pure OOT kernel plugins (including `989` kernels in `libr4d_nemochonk.so` and `192` new pair kernels in `ktqi.so`).
  - `tools/chain_scalar_audit_oot.py --check` (`3,469` chained kernels, `0` Rule-1, `0` Rule-2 violations) and `tools/radisa_audit_oot.py` (`100.0%` decoded, `0` errors, `0` incomplete across all `11/11` binaries).
  - Live `gfx1201` GPU CTests on `2x R9700`: `libr4d_nemochonk_gpu_test` (2-GPU P2P + new `Part B3` multi-seq `HALVES == 1` test) ALL PASS; `ktqi_twopass` (`3,548/3,548`) and `ktqi_twopass_nofuse` (`3,548/3,548`) 100% PASS.
  - Live `stilldeadcode/radiance:2.14.0` NemoChonk-Nano 95B `m382` TP2 gate (default TP2 and `RADIANCE_NEMO_I8PREFILL=1`): `c=1`, single-step `N=4`, multi-step `c=4`, and `23,439`-token needle (`14,753..14,755 tok/s`) 100% exact, `0` `dmesg` errors.
  - Docker packaging smoke (`tools/smoke_docker_oot.sh --tarball`): `bind-tarball` and `overlay-tarball` PASS under default uid and `--user 1000:1000`.

### Contributors
Thank you to everyone who contributed code, audits, bug reports, and testing for this release:

- **[@goodman-b](https://git.stilldeadco.de/goodman-b)**: Contributed the lossless HEPH segment repacker for TP4 width-split serving (PR #742), TP4 `WideWrite` and TBO sizing-declare invariance fixes for NemoChonk (PR #744), TP4 one-shot P2P sandwich AR widening for Muse Glimmer (PR #746), and fused `cub` Q+GATE and K+V pair GEMM kernels up to `M=128` for `ktqi` and `museglimmer_ktq` (PR #718).
- **[@keptn42](https://codeberg.org/keptn42)**: Audited NemoChonk dual-lane and `r4dchain` overlap paths, fixed the `HALVES == 1` multi-sequence prefill LDS race (PR #754, Closes #751), fixed SDSA Lane-1 concurrent buffer registration (PR #755, Closes #752), eliminated remaining 64-bit VGPR pointer-carry loops across NemoChonk prefill, `kpar2`, and `ple_conv_w4` kernels (PR #756, Closes #753), fixed non-16 `M > 16` pair K-split scratch sizing and GPU parity tests (PR #759, Closes #758), and verified and packaged `ktq-2.14.0-r0.7.19`.
- **[@Hero422](https://codeberg.org/Hero422)**: Bisected NemoChonk `r0.7.10`..`r0.7.17` faults and surfaced the multi-sequence prefill wrong-answer reproducer on `main + #739` that led to the `scan3` barrier fix (Issue #751, PR #754, Ref #672).
- **[Code000](https://github.com/Code000-211)**: Audited NemoChonk `r0.7.10`..`r0.7.16` kernel overlap paths and prompted the full dual-lane and `r4dchain` protocol audit that uncovered Issues #751 and #752 (Ref #672).
- **`GENKI`**: Reported the `RADIANCE_NEMO_I8PREFILL` prefill fault leading to the `nemo_gemm_8a8_prefill` SGPR-base hardening (Issue #753, PR #756, Ref #672).
- **[@Hudendudel](https://git.stilldeadco.de/Hudendudel)**: Reported `r0.7.17` NemoChonk `m382` TP2 fault logs isolating the remaining `kpar2` and `r4dchain_prefetch` pointer-carry paths (Issue #748, Ref #756).
- **`shadily_subtype677`**: Reported the `r0.7.16` stock-voltage `cwsr_enable=1` fault and freeze confirming the need for the `r0.7.17`..`r0.7.19` NemoChonk stability fixes (Ref #672).
- **[@primitive](https://git.stilldeadco.de/primitive)**, **[@vishnudasvr07](https://git.stilldeadco.de/vishnudasvr07)**, and **[@neuvoai-org](https://git.stilldeadco.de/neuvoai-org)**: Reported NemoChonk host page-cache prefill behavior (Issue #735), Muse Glimmer `f16` prefill feedback (Issue #750), and Radiance `2.14.0` core findings (Issue #757).

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.14.0-r0.7.18...ktq-2.14.0-r0.7.19

## ktq-2.14.0-r0.7.18 (2026-12-30)

> **Drop-in performance and stability upgrade for `stilldeadcode/radiance:2.14.0` (Plugin ABI 54):** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Faster lossless prompt processing across dense models:** Overhauls lossless prompt math for dense models so Muse Glimmer and Gemma 4 process long prompts noticeably faster on one and two cards without giving up any accuracy.
- **Hardened RDNA 4 stability across six model families:** Brings every GPU kernel in Gemma 4, Qwen 4, Ripple, and DeepSeek-V4.1 within AMD RDNA 4 register and shared-memory limits, removes remaining multi-dimensional launch grids, and hardens NemoChonk weight-address tracking against voltage-margin pointer flips.
- **Faster multi-card NemoChonk serving:** Gathers speculative candidate tokens across all four cards before scoring to cut redundant multi-card work, and restores full prompt tile reuse on NemoChonk while keeping RDNA 4 stability limits intact.
- **Flexible Hy4.1-Flash expert layouts:** Adds support for mixed-rate and mixed-codebook routed experts on plain sigmoid routers so Hy4.1-Flash containers can combine multiple precision tiers in a single model.
- **Repeatable release benchmark templates:** Adds standardized BetterBench templates and a history tool so every release can be compared apples to apples on the same presets.

### Added

- **Multi-cohort `ktqi` routed experts on plain sigmoid routers (PR #711):**
  - Enabled mixed-rate, mixed-codebook (`cub` + `mad`), and optional protected BF16 routed experts on plain sigmoid routers (including `hyv4flash`) in `common/ktq_arch/rad_block_moe_q_ktq.h` with bounds-checked router row and correction-bias reordering (`rad_weight_row_order`) and full unit tests in `plugins/ktqi/tests/ktqi_moe_cohort_arch_test.cpp`.
- **Standardized BetterBench release templates and history tool (PR #736, Closes #687):**
  - Added `benchmarks/README.md`, `benchmarks/templates/` (`matrix.json`, 6 stock-Radiance-valid serving presets, and standardized corpus configs), `benchmarks/releases/INDEX.md`, and `tools/run_release_bb.py` with container filename/codebook/SHA-256 guards and privacy/ASCII scrubbing (`6/6` unit tests in `tools/tests/test_run_release_bb.py`).

### Performance

- **Overhauled pure `F16` dense prefill in `ktqi` (PR #731, Closes #727):**
  - Added block-local K-contiguous `T2-DQ` (`BM=128, BN=256, KC=4` XOR-swizzled default + `BM=256`), `DQ=true` (`0`-ULP match to `nt_pass`), wave-occupancy-aware MALL chunking (`ktqi_t2_dq_nchunks_for`), `<= 192` VGPRs, `0` spills, `0` `ttmp7`.
  - Added single-pass Cooperative-LDS `ktqi_k2_gemm_kernel` (`K2`) for `M = 129..512` (`768` for `K > 8192`) and skinny `N == 128` projections (`1.95x` on `128 x 6656` at `M = 2048`), replaced global atomics in `ktqi_suh_mat_a` with 2-barrier LDS prep, and vectorized `ktqi_aq_rmsnorm_body` (`v2u` 64-bit loads/stores).
- **Pure `F16` prefill fusions and WMMA FlashAttention routing in `museglimmer_ktq` and `libr4d_museglimmer` (PR #730, PR #740, Closes #728):**
  - Wired `lay.prep_down` (`silu_mul + suh + FWHT128`) and fused `muse_sandwich_norm_rot` across `step()` and `trunk_overlap()`, optimized `r4d_muse_qk_norm_rope_kv` with `r4d_cliff_rows` and 1-WG/row fallback, capped `muse_attn_paged_gate` at `q_len <= 64` (`RADIANCE_MUSE_ATTN_GATE_MAX_Q`) so `q_len > 64` prefill uses stock Radiance FP16 WMMA `attn_paged` + `muse_sigmoid_mul`, and set `kMusePipeF16AutoMin = 512`.
  - Verified live on Muse Glimmer 1.5 30B `v2.3 cub m545` (`230 W`): TP1 `2K..64K` prefill up `+9.6%` to `+23.4%` (`1,513 / 1,764 / 1,775 / 1,743 / 1,676 tok/s`); TP2 `2K..64K` prefill `2,655 / 2,867 / 2,942 / 2,877 / 2,764 tok/s`.
- **Pure `F16` prefill fusions, `h256 gqa=2` FlashAttention, and MALL-staged TP2 P2P AR in `gemma4_ktq` and `libr4d_gemma4` (PR #732, Closes #729):**
  - Wired `Gemma4Mlp::prep_down` (`gelu_mul`, saving `9.84 GiB/card` TP2 / `19.7 GiB` TP1 per 4K chunk on 31B), enabled `shared_suh` `prep_gu`, fused `o_proj` rotation into `g4_attn_paged_rot`, added `h256 gqa=2` windowed FlashAttention covering all 50/60 SWA layers on 31B and 40/48 on 12B, hoisted `h512 v2` `i8` scale loads, added coarse-grained MALL-staged TP2 P2P `my_stage` in `g4_ar2_sandwich_rot`, and set `RADIANCE_G4_PREFILL_PIPE` `F16` overlap floor to `8192`.
- **Cross-rank pre-gather exact `ktqi_rerank` on TP4 for `nemochonk_ktq` (PR #725, Closes #717, `@goodman-b`):**
  - Pre-gathers candidate tokens across all ranks (`all_gather` + `row_topk_merge`) when `TP > 2` and `ktqi_rerank` is declared, eliminating redundant per-rank speculative rerank passes on 4-card setups while preserving `couple_state` sizing for stock Radiance `v2.14.0`.
- **Restored 128-row `i8a8` prefill tile via 16-wave `PWA=4` in `libr4d_nemochonk.so` (PR #733, Ref #713):**
  - Added a 16-wave `PWA=4` (`kBM=128`, `19.5 KiB` LDS, `147..150` used / `152` reserved VGPRs, `0` spills/scratch/`ttmp7`) specialization to `nemo_gemm_8a8_prefill_kernel`, recovering NemoChonk-Nano `m382` TP2 `2K..64K` prefill by `+0.9%` to `+2.2%` vs `r0.7.17`.
- **16 KiB LDS occupancy and 1D grid flattening in `libr4d_ricursive.so` and `libr4d_deepseek41.so` (PR #737, PR #738, Closes #694, Closes #695):**
  - Overlapped `find_tile` scratch with `s_kv`/`s_k` in `r4d_attn_paged_gqa10.hip` (`16,424 -> 16,384 B`, `0` kernels `> 16 KiB`) and flattened all 2D/3D grids in `libr4d_ricursive.so` (`18/18` kernels `<= 192` VGPRs, `0` `ttmp7`).
  - Replaced `8,192 B` shared key cache in `ds41_topk_single_kernel` with a 2-VGPR thread-private cache, narrowed `s_i` to `int16_t` and unioned disjoint `Ds41PcnLds` / gather scratch in `ds41_ar8_gather_mhc_pcn_tail_kernel`, compacted `RsScatterLds` indices to 16-bit (`18,584 -> 12,552 B`, `0` kernels `> 16 KiB`), and flattened all 2D grids in `libr4d_deepseek41.so` (`244/244` kernels `<= 192` VGPRs, `0` `ttmp7`).

### Fixed

- **Preserved in-place `A.x` writeback in TP2 `g4_ar_sandwich_rmsnorm_rot` when `res` is null (PR #743, Ref #729):**
  - Gated `skip_x` in `g4_ar2_sandwich_body` (`plugins/libr4d_gemma4/r4d_g4_ar_sandwich.hip`) on `RES && ROT && (A.y == nullptr)` so `Gemma4Head::j_pre` (`RES=false, need_y=false`) writes the all-reduced residual stream back to `b_x` on TP2, restoring full Gemma 4 31B TP2 MTP decode acceptance (`107.0 -> 148.3 tok/s`).
  - Removed aliasing `__restrict__` qualifiers on `sr4`/`yb4` when `SRC_IN_LDS` is true and added `RES=false, emit_y=false` (`M=1, 7, 40`, loopback and 2-GPU P2P) 0-ULP writeback checks to `libr4d_gemma4_gpu_test`.
- **Hardened `nemo_aload` base addressing in `libr4d_nemochonk.so` against 64-bit VGPR carry flips (PR #739, Ref #672, `@goodman-b`):**
  - Added an opaque `+v` barrier on the 32-bit tile offset `voff` on `__GFX12__` in `r4d_gemm_i8a8_nemo.hip` so LLVM 24 `LoopStrengthReduce` keeps the wave-uniform weight pointer `abase` in immutable SGPRs (`s[base:base+1]`) across all 90 `kpar2` and `relu2_had_i8g` kernels (`0` remaining 64-bit VGPR carry-loop loads, `0` VGPR increase).
- **Capped all `libr4d_gemma4.so` kernels to `<= 192` used and reserved VGPRs for `gfx1201` CWSR safety (PR #723, Closes #719, Ref #672):**
  - Eliminated all `60` over-192 used/reserved VGPR kernels (`0` spills/scratch/`ttmp7`) and reworked `g4_attn_h512_prefill_v2_kernel` to a 32-wave `NS=4`, `DQ=128`, `R=128` 64 KiB LDS layout.
- **Capped all `libr4d_qwen4moe.so` and `libr4d_qwen4_prefill.so` kernels to `<= 192` used and reserved VGPRs and `0` `ttmp7` for `gfx1201` CWSR safety (PR #722, Closes #720, Ref #672):**
  - Eliminated all `34` + `8` over-192 VGPR kernels and all `148` + `8` 2D/3D `ttmp7` grids across `libr4d_qwen4moe.so` (`410` kernels) and `libr4d_qwen4_prefill.so` (`10` kernels) with `0` spills and `0` private scratch.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + all `ctest -L host` suites + `110/110` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors).
  - `tools/spill_audit_oot.py --check --check-scratch`: `0` spills and `0` private scratch across all `11/11` OOT kernel binaries; `--max-vgpr 192 --check-ttmp7` clean across `libr4d_nemochonk.so`, `libr4d_gemma4.so`, `libr4d_qwen4moe.so`, `libr4d_qwen4_prefill.so`, `libr4d_museglimmer.so`, `libr4d_ricursive.so`, and `libr4d_deepseek41.so`.
  - `tools/chain_scalar_audit_oot.py --check` (`0` violations) and `tools/radisa_audit_oot.py` (`0` errors, `0` incomplete across all `11/11` binaries; `10/11` binaries `0` warnings).
  - GPU CTests on AMD Radeon AI PRO R9700 (`gfx1201`): `test_aq` (`493/493`), `test_r16` (`244/244`), `ktqi_gpu_test`, `test_twopass --quick` (`1,363/1,363` `0`-ULP), `libr4d_museglimmer_gpu_test` (`55/55`), `libr4d_gemma4_gpu_test` (1-card + 2-card P2P), `libr4d_qwen4moe_gpu_test`, `libr4d_qwen4_prefill_gpu_test`, `libr4d_nemochonk_gpu_test`, `libr4d_ricursive_gpu_test`, and `libr4d_deepseek41_gpu_test` all PASS.
  - Live `stilldeadcode/radiance:2.14.0` + unpacked final tarball BetterBench `26.12.2.2` verification on `2x R9700` (`230 W`, `tp-wire: exact`, lossless `f16` prefill, `0` errors across all 5 presets; full reports in `benchmarks/releases/ktq-2.14.0-r0.7.18/` and `benchmarks/releases/INDEX.md`):
    - Muse Glimmer 1.5 30B `v2.3 cub m545` TP2: `176.6 tok/s` decode, `c=8 387.0 tok/s`, `8K / 64K` prefill `2,805.4 / 2,740.4 tok/s`.
    - Muse Glimmer 1.5 30B `v2.3 cub m545` TP1: `107.3 tok/s` decode, `c=8 240.1 tok/s`, `8K / 64K` prefill `1,727.8 / 1,662.6 tok/s`.
    - Gemma 4 31B `cub m575` TP2: `148.3 tok/s` decode, `c=8 502.3 tok/s`, `8K / 64K` prefill `2,613.3 / 2,056.5 tok/s`.
    - Gemma 4 31B `cub m575` TP1: `84.4 tok/s` decode, `c=8 296.9 tok/s`, `8K / 64K` prefill `1,438.7 / 1,099.0 tok/s`.
    - NemoChonk-Nano 95B `m382` TP2: `307.1 tok/s` decode, `c=8 823.8 tok/s`, `8K / 64K` prefill `13,024.7 / 13,336.0 tok/s`.
  - Docker packaging smoke (`tools/smoke_docker_oot.sh --tarball`): `bind-tarball` and `overlay-tarball` PASS under default uid and `--user 1000:1000` (`24/24` OOT plugins active, `445` cross-plugin ops `0` disagree).

### Contributors
Thank you to everyone who contributed code, reviews, and verification for this release:

- **[@goodman-b](https://git.stilldeadco.de/goodman-b)**: Contributed cross-rank pre-gather exact `ktqi_rerank` for TP4 NemoChonk speculative decoding (PR #717, PR #725) and hardened `nemo_aload` SGPR base addressing across all 90 `kpar2` / `relu2_had_i8g` kernels with single-variable stock-voltage confirmation (PR #739, Ref #672).
- **[@keptn42](https://codeberg.org/keptn42)**: Overhauled pure `F16` dense prefill across `ktqi`, `museglimmer_ktq`, `libr4d_museglimmer`, `gemma4_ktq`, and `libr4d_gemma4` (PRs #730, #731, #732, #740, #743, Closes #727, #728, #729); hardened `libr4d_gemma4.so`, `libr4d_qwen4moe.so`, `libr4d_qwen4_prefill.so`, `libr4d_ricursive.so`, and `libr4d_deepseek41.so` to `<= 192` VGPRs, `<= 16 KiB` LDS where targeted, and `0` `ttmp7` (PRs #722, #723, #737, #738, Closes #694, #695, #719, #720); restored 128-row NemoChonk `i8a8` prefill tiling (PR #733); enabled multi-cohort `ktqi` experts on plain sigmoid routers for Hy4.1-Flash (PR #711); added standardized BetterBench release templates and history tooling (PR #736, Closes #687); and verified host/GPU parity, 11-binary ISA/spill/chain audits, and live tarball BetterBench runs for `ktq-2.14.0-r0.7.18`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.14.0-r0.7.17...ktq-2.14.0-r0.7.18

## ktq-2.14.0-r0.7.17 (2026-12-29)

> **Drop-in bugfix upgrade for `stilldeadcode/radiance:2.14.0` (Plugin ABI 54):** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Hardened RDNA 4 stability for NemoChonk models:** Brings every NemoChonk GPU kernel within AMD RDNA 4 register-preemption limits and flattens remaining multi-dimensional launch grids, targeting the rare multi-card memory faults seen under long-context and concurrent loads while keeping decode throughput intact.
- **Stricter automated safety checks for plugin builds:** Adds binary-level register-limit (both used and hardware-reserved) and launch-grid checks so regressions are caught automatically before any plugin ships.
- **Documentation privacy cleanup:** Removes a stray private repository link from the project overview and adds an automated privacy guard to the repository linter.

### Fixed

- **Capped all `libr4d_nemochonk.so` kernels to `<= 192` used and reserved VGPRs and `0` `ttmp7` for `gfx1201` CWSR safety (PR #716, Closes #713, Ref #672):**
  - Eliminated all `155` kernels exceeding `192` used or `COMPUTE_PGM_RSRC1` reserved VGPRs (down from max used `239` / max reserved `248` to max used `192` / max reserved `192`) and flattened all `136` remaining 2D/3D `ttmp7` grids to 1D across `18` files (`common/r4d/r4d_ar_seq.h` and `plugins/libr4d_nemochonk/`), while keeping `0` spills and `0` private scratch across all `987` kernels.
  - Replaced static shared memory exceeding 8-wave/SIMD occupancy thresholds with dynamic `extern __shared__` allocations and switched `R4D_WAVES(6)` / `R4D_WAVES(7)` / `amdgpu_waves_per_eu(6, 6)` to single-arg `amdgpu_waves_per_eu(8)` so LLVM 24 does not pad `COMPUTE_PGM_RSRC1` above `192` VGPRs.
  - Trimmed live VGPR pressure without spills across `r4d_gemm_i8a8_nemo.hip` (single-buffered `bq[4]` with on-the-fly unpack, unified `n6144_g256` pass loop, `kPfTA=2` prefill), `r4d_mqa_sparse_pair_h256.hip` / `r4d_mqa_sparse_fp8w.h` (`kV=2`, `kQReg8=1`, per-wave dynamic LDS accumulator staging), `r4d_gdp_update_rsplit.hip` (`kChunk=3`, `kAbBatch=3`, `kRepChunk=2` for `THR=256`), `r4d_gdp_scan3.h`, and `r4d_dsa_score_prefill.hip`.
  - Passed flattened block indices and grid widths (`bk`/`nb`, `row`/`nrow`) into `r4d_ar_seq_take_bn` and `arn_seq_take_bn` so 1D MTP all-reduce kernels keep exact double-buffered slot parity across ranks.
- **Removed private repository link from `README.md` and added privacy guard (PR #712):**
  - Removed the private tooling repository link from `README.md` and extended `tools/lint_repo.py --privacy` (with unit tests) to block private repo references in public files.

### Added

- **Binary `--max-vgpr` (used and `COMPUTE_PGM_RSRC1` reserved) and `--check-ttmp7` gates in `tools/spill_audit_oot.py` (PRs #714, #715):**
  - Added `--max-vgpr N` and `--check-ttmp7` checks with unit tests to `tools/spill_audit_oot.py` (PR #714).
  - Extended `--max-vgpr` to decode `COMPUTE_PGM_RSRC1` hardware-reserved VGPRs in addition to `.vgpr_count` so static-LDS and wave-bound padding above `192` VGPRs is caught directly on compiled `.so` binaries (PR #715, `@Hero422`).

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` (`41` Markdown files, `567` ASCII/hygiene files) and `tools/validate_ci_configs.py` (`29` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors).
  - `tools/spill_audit_oot.py --check --check-scratch`: **`6,987/6,987` kernels across all `11/11` OOT kernel binaries with `0` spills and `0` private scratch**.
  - `tools/spill_audit_oot.py --check --check-scratch --max-vgpr 192 --check-ttmp7 libr4d_nemochonk.so`: **`987/987` kernels with `0` spills, `0` private scratch, `0` >192 used/reserved VGPRs (`max used=192`, `max reserved=192`), and `0` `ttmp7`**.
  - `tools/chain_scalar_audit_oot.py --check`: `0` unflushed `s[0:1]` loads and `0` post-acquire scalar loads across all `libr4d_nemochonk` chained kernels.
  - `tools/radisa_audit_oot.py`: full 11-binary `gfx1201` suite (`7,179` kernels, `31,629,974/31,629,974` instructions decoded, `0` errors, `0` incomplete; `10/11` binaries `0` warnings, leaving only the `4` pre-existing LLVM 24 `VOPD_SOURCE_HI` `[REVIEW]` notices on `libr4d_nemochonk.so`).
- **Live RDNA 4 (`gfx1201`) GPU parity and BetterBench `26.12.2.2` verification (`stilldeadcode/radiance:2.14.0`, `2x R9700`, `230 W`, vendor `temp 1.0`, `tp-wire: exact`):**
  - `libr4d_nemochonk_gpu_test`: `ALL PASS` (`24.8s`, `0` failures).
  - NemoChonk-Nano-95B `m382` (HEPH) TP2 (`1M`, `fp8` KV, `mtp-kv-fp8: true`, `tp-wire: exact`, `prefill-span: 2`, `draft-verify: traversal`, `draft-depth: adaptive`, `392/392` requests, `0` errors, `0` `dmesg` faults): `310.1 tok/s` combined decode (`+1.4%` vs `r0.7.16` `305.7 tok/s`; `TTFT p50 38 ms`, `update p99 9.9 ms`), `c=1/2/4/8` `293.1 / 436.7 / 605.9 / 811.8 tok/s` (`c=1` per-req median `326.2` vs `316.2 tok/s`), `2K..64K` prefill `11,218 / 13,067 / 13,491 / 13,487 / 13,361 tok/s`.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.14.0`):**
  - Verified on `radiance-ktq-2.14.0-r0.7.17-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
Thank you to everyone who reported faults, captured dumps, bisected flags, audited binaries, and contributed fixes for this release:

- **[@Hero422](https://codeberg.org/Hero422)**: Added `COMPUTE_PGM_RSRC1` hardware-reserved VGPR detection to `spill_audit_oot.py --max-vgpr` (PR #715), reported multi-bit NemoChonk `m332` faults and wrote standalone HSA register/CWSR diagnostics (Issue #672), diagnosed LLVM static-LDS/wave-bound VGPR padding (Issue #713), and flagged the leftover private repository link in `README.md` (PR #712).
- **[Code000](https://github.com/Code000-211)**: Audited the shipped `r0.7.16` `libr4d_nemochonk.so` binary for remaining `> 192` VGPR and `ttmp7` kernels (kicking off Issue #713), identified the static-LDS `R4D_WAVES(8)` relaxation behavior, and audited `r0.7.10`..`r0.7.16` overlap and WHT6 triggers (Issue #672).
- **`chillMute`**: Reported and cross-machine reproduced the `r0.7.10`..`r0.7.14` NemoChonk-Nano `h382` / `m382` memory faults, captured the device-0 `RADIANCE_NEMO_PREFILL_OVERLAP=0` dump, and helped rule out `mtp-kv-fp8` and `weight-prefetch` (Issue #672).
- **[@danielcherubini](https://git.stilldeadco.de/danielcherubini)**: Confirmed and logged the matching NemoChonk `m332` TP2 memory fault on Radiance `2.14.0` + `r0.7.16` (Issue #672).
- **`GENKI`**: Captured and shared the `r0.7.15` NemoChonk fault isolation matrix across chaining and prefill-overlap flags (Issue #672).
- **[@keptn42](https://git.stilldeadco.de/keptn42)**: Eliminated all `155` over-192 used/reserved VGPR kernels and all `136` `ttmp7` 2D/3D grids in `libr4d_nemochonk.so` with `0` spills and `0` private scratch (PR #716, Closes #713); added `--max-vgpr` and `--check-ttmp7` binary checks to `spill_audit_oot.py` (PR #714); removed private tooling links from `README.md` and added a privacy guard to `lint_repo.py` (PR #712); verified host/GPU parity, full 11-binary ISA/spill/chain audits, and live NemoChonk-Nano `m382` TP2 BetterBench; and packaged `ktq-2.14.0-r0.7.17`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.14.0-r0.7.16...ktq-2.14.0-r0.7.17

## ktq-2.14.0-r0.7.16 (2026-12-29)

> **Drop-in upgrade for `stilldeadcode/radiance:2.14.0` (Plugin ABI 54):** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Full model accuracy out of the box on long prompts:** Restores lossless prompt processing by default so every model matches its published quality without extra settings, and sets all multi-card example configs to exact lossless card-to-card communication. Users who want faster long prompts on dense models can opt in to a cleaner, higher-accuracy fast mode or apply it only to feed-forward layers while keeping attention exact.
- **Faster multi-user serving and smoother response times:** Improves concurrent serving speed and reduces response jitter across Muse Glimmer, NemoChonk-Nano, Qwen 4, Gemma 4, and Bailing models, while hardening RDNA 4 GPU execution stability across all active model families.
- **Zero GPU register spills across all 11 kernel plugins:** Eliminates the last remaining register spills on Hy4.1-Flash, making every shipped RDNA 4 kernel plugin completely spill-free and scratch-free.
- **Cleaner NemoChonk serving presets and KTQuant model catalog:** Removes redundant checkpoint settings and aligns prompt chunk spans across NemoChonk example configs, and adds an automated KTQuant Hugging Face model catalog for upgrade tooling.

### Added

- **Automated KTQuant Hugging Face model catalog (PR #692):**
  - Added `tools/generate_model_catalog.py` to generate `model-catalog.json` strictly from the `ktquant` Hugging Face organization for upgrade tooling.
- **Selective `:ffn` prefill mode for `RADIANCE_KTQ_PREFILL` (PR #709, Closes #700):**
  - Added the optional `:ffn` suffix to `RADIANCE_KTQ_PREFILL` (for example `i8g128:ffn` or `fp8g128:ffn`) in `common/ktq_arch/ktq_dense_op.h` so users can keep attention projections in lossless `f16` while accelerating FFN prefill across all 11 KTQ architecture plugins.

### Performance

- **Fused per-128-K scaled INT8 prefill for `cub` weights (PR #709, Closes #700):**
  - Replaced the lossy fixed-grid `clip=3.50` INT8 prefill path (`a8_launch`) for `cub` weights with fused per-row per-128-K dynamically scaled INT8 (`fp8_launch` with `i8=1`) using packed-FP16 weight quantization (`i8_pack4_f16`, `KTQI_I8W_FP16_MAX_INV=32768.0f`, exact FP32 fallback), lifted the `M >= 4096` fused-kernel ban, extended `waves_per_eu(6, 6)` across `NW=2/3`, preloaded `ws` vectors before `i=0`, and hoisted `neg_bias` into an SGPR.
  - Live TP2 `wikitext-2-raw-v1/test` KLD (`287,883` positions, Muse Glimmer 1.5 30B `m595`, `230 W`, `bf16` KV, `tp-wire: exact`): default `off` (`f16`) `0.001212` mean / `0.000375` median / `98.585%` top-1 (`181 s`); opt-in `i8g128:ffn` `0.001486` mean / `0.000471` median / `98.415%` top-1 (`149 s`, `+21.5%` wall speedup, cuts `54.4%` of old `r0.7.15` KLD overhead); opt-in `i8g128` `0.001587` mean / `0.000509` median / `98.347%` top-1 (`143 s`, `+26.6%` wall speedup) vs old `r0.7.15` `clip=3.50` `0.001813` mean / `0.000596` median / `98.226%` top-1 (`135 s`).
- **3.41x faster `ktqi_rerank` via strip-pair cones and padded LDS (PR #701, Closes #698):**
  - Accelerated `ktqi_rerank` with all-M cone grouping, bank-conflict-free padded `w_lds`, rate-sized VMEM loads, and strip-pair parallelism (`3.41x` faster on live Muse Glimmer rerank shapes, 0-ULP parity).
- **Zero-spill `libr4d_hy4flash` `ar_ihc_junction` (PR #705, Closes #691):**
  - Eliminated all 16 SGPR/scratch spills across `ar_ihc_junction` 2-rank and 4-rank kernels in `libr4d_hy4flash`, bringing all `11/11` OOT kernel binaries to `0` spills and `0` private scratch (and `libr4d_hy4flash.so` `radisa` warnings down to `0`).
- **RDNA 4 LDS, VGPR, and 1D-grid optimizations across six kernel libraries (PRs #702, #703, #704, #706, #707, #708; Closes #688, #689, #690, #693, #696, #697):**
  - `ktqi` (`PR #702`): Flattened 2D grids in `ktqi_rerank` `rr_score`, `ktqi_aq_rmsnorm`, and `embed_ktqi` to eliminate `gfx12` `ttmp7` overhead.
  - `libr4d_museglimmer` (`PR #707`): Capped `muse_attn_wmma` VGPRs `<= 192` for `gfx1201` CWSR safety and flattened 2D/3D attention grids.
  - `libr4d_nemochonk` (`PR #704`): Capped 4-wave sparse MQA and GDP anchor VGPRs `<= 192` and flattened GDP 2D/3D grids (`+3.4%` at `c=4`, `+2.7%` at `c=8` in live TP2 BetterBench).
  - `libr4d_qwen4moe` (`PR #703`): Fitted `qsa_score_h16_wmma` into 16/32 KiB LDS cliffs, capped VGPRs `<= 192`, and flattened 2D grids.
  - `libr4d_bailing` (`PR #706`): Fitted `router_sigmoid_group_scatter_kernel` into 16 KiB LDS and flattened the router 2D grid.
  - `libr4d_gemma4` (`PR #708`): Flattened 2D/3D attention grids across `g4_attn_wmma`, `flash_prefill`, `h512_prefill`, and `merge`.

### Fixed

- **Restored lossless `f16` default for `RADIANCE_KTQ_PREFILL` and exact wire defaults (commit `fe009822`, PR #709, Closes #700):**
  - Reverted `RADIANCE_KTQ_PREFILL` default from `i8g128` back to `off` (`f16`) in `common/ktq_arch/ktq_dense_op.h` and kept `cub` decode/verify (`M <= 128`) in exact `f16` even when `int8-verify` is active, preventing silent KLD inflation on high-bit `cub` dense models.
- **Standardized `tp-wire: exact`, removed `checkpoint-dtype: bf16`, and aligned `prefill-span: 2` on NemoChonk examples (PR #699):**
  - Switched all multi-card example configs (including `-fast` profiles) to `tp-wire: exact` with `wht6` documented as opt-in, dropped redundant `checkpoint-dtype: bf16` from all 7 NemoChonk examples, and aligned `prefill-span: 2` with `max-num-batched-tokens: 4096`.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` (`29` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors) and `rad-schemas` (`32` shared ops vs `libr4d.so`, `0` disagree).
  - `tools/spill_audit_oot.py --check --check-scratch`: **`6,993/6,993` kernels across all `11/11` OOT kernel binaries with `0` spills and `0` private scratch** (`3,404` `ktqi.so`, `441` `ktqi_heph.so`, `993` `libr4d_nemochonk.so`, `616` `libr4d_gemma4.so`, `543` `libr4d_hy4flash.so`, `410` `libr4d_qwen4moe.so`, `266` `libr4d_museglimmer.so`, `244` `libr4d_deepseek41.so`, `48` `libr4d_bailing.so`, `18` `libr4d_ricursive.so`, `10` `libr4d_qwen4_prefill.so`).
  - `tools/chain_scalar_audit_oot.py --check`: `3,373` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire.
  - `tools/radisa_audit_oot.py`: full 11-binary `gfx1201` suite (`7,185` kernels, `31,755,325/31,755,325` instructions decoded, `0` errors, `0` incomplete; `10/11` binaries `0` warnings, leaving only `4` pre-existing advisory LLVM 24 `[REVIEW]` notices on unmodified `libr4d_nemochonk.so`).
- **Live RDNA 4 (`gfx1201`) GPU suites and BetterBench `26.12.2.2` verification (`stilldeadcode/radiance:2.14.0`, `R9700`, `230 W`, vendor `temp 1.0`, `tp-wire: exact`, default `f16` prefill):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass (`1,274.8s`).
  - Muse Glimmer 1.5 30B `v2.3 m545` TP1 (`256K`, `i8` KV, `draft-verify: traversal`, `0` errors): `111.7 tok/s` combined decode (`TTFT p50 213 ms`, `update p99 46.3 ms`), `c=1/2/4/8` `103.2 / 174.8 / 225.8 / 263.3 tok/s` (`+6.4% / +9.8% / +2.9%` at `c=1..4` vs `r0.7.13`), `2K..64K` lossless `f16` prefill `2,356 / 2,488 / 2,452 / 2,345 / 2,134 tok/s`.
  - Muse Glimmer 1.5 30B `v2.3 m545` TP2 (`1M`, `i8` KV, `tp-wire: exact`, `draft-verify: traversal`, `0` errors): `179.9 tok/s` combined decode (`TTFT p50 134 ms`, `update p99 28.9 ms`), `c=1/2/4/8` `163.0 / 273.1 / 369.5 / 393.0 tok/s`, `2K..64K` lossless `f16` prefill `3,603 / 3,967 / 4,092 / 3,999 / 3,790 tok/s`.
  - NemoChonk-Nano-95B `m382` (HEPH) TP2 (`1M`, `fp8` KV, `mtp-kv-fp8: true`, `tp-wire: exact`, `prefill-span: 2`, `draft-verify: traversal`, `draft-depth: adaptive`, `0` faults / `0` errors): `305.7 tok/s` combined decode (`TTFT p50 38 ms`, `update p99 9.8 ms`), `c=1/2/4/8` `293.2 / 442.3 / 619.3 / 822.4 tok/s` (`+3.4%` at `c=4`, `+2.7%` at `c=8` vs `r0.7.15`), `2K..64K` prefill `11,433 / 13,417 / 13,870 / 13,879 / 13,730 tok/s`.
  - Gemma 4 31B Wave 3 `m575` TP2 (`256K`, `i8` KV, `tp-wire: exact`, `draft-window: adaptive`, `0` errors): `148.8 tok/s` combined decode (`TTFT p50 102 ms`, `update p99 31.1 ms`), `c=1/2/4/8` `136.1 / 239.0 / 371.8 / 491.2 tok/s`, `2K..64K` lossless `f16` prefill `2,186 / 2,657 / 2,557 / 2,375 / 2,041 tok/s`.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.14.0`):**
  - Verified on `radiance-ktq-2.14.0-r0.7.16-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- `xza.nomad`: Flagged the `prefill-span: 8` vs `max-num-batched-tokens: 4096` mismatch and redundant `checkpoint-dtype: bf16` entries in the NemoChonk example configs (PR #699).
- [@keptn42](https://git.stilldeadco.de/keptn42): Restored lossless `f16` default prefill, replaced `cub` fixed-grid `clip=3.50` INT8 with fused per-128-K scaled INT8, and added opt-in `:ffn` prefill mode (PR #709, Closes #700); shipped eight RDNA 4 kernel optimizations across `ktqi`, `libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_qwen4moe`, `libr4d_bailing`, and `libr4d_gemma4` eliminating all remaining spills and `ttmp7` 2D/3D grids (PRs #701-#708, Closes #688-#691, #693, #696-#698); standardized `tp-wire: exact` and NemoChonk example configs (PR #699); added the automated KTQuant Hugging Face model catalog (PR #692); verified full host/GPU CTests, ISA/spill/chain/schema audits, and four live `v2.14.0` BetterBenches; and packaged `ktq-2.14.0-r0.7.16`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.14.0-r0.7.15...ktq-2.14.0-r0.7.16

## ktq-2.14.0-r0.7.15 (2026-12-29)

> **Radiance v2.14.0 (Plugin ABI 54) release:** Targets unmodified `stilldeadcode/radiance:2.14.0` (Plugin ABI 54) across all 24 plugins. Upgrade your Radiance image to `stilldeadcode/radiance:2.14.0` together with this plugin tarball. Current KTQ-v1 models, HEPH models, and legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion is required.

### Highlights

- **Full support for stock Radiance `v2.14.0` (Plugin ABI 54):** Rebuilds and updates all 24 plugins (`11` RDNA 4 kernel libraries, `12` architecture plugins, and `1` quantizer) for `stilldeadcode/radiance:2.14.0`, carrying forward upstream architecture bugfixes across NemoChonk, Hy4.1-flash, DeepSeek-V4.1-Flash, Muse Glimmer, Gemma 4, and Qwen 4.
- **RDNA 4 `gfx12` TTMP7 2D-grid fault fix across all 64 OOT prefill GEMMs:** Flattens 2D prefill grids to 1D across `ktqi` and `libr4d_nemochonk` to match Radiance `v2.14.0`'s `gfx12` TTMP7 safety fix (`0/64` `ttmp7` hits in binary ISA verification).
- **Stronger multi-user Muse Glimmer throughput and zero-fault NemoChonk HEPH on `v2.14.0`:** Live two-card BetterBench on Muse Glimmer 1.5 30B `v2.3 m545` gains `+10.4%` at `c=2` and `+5.0%` at `c=4` with parity across decode and `2K..64K` prefill, while NemoChonk-Nano `m382` (HEPH) hits `304.9 tok/s` combined decode, `800.6 tok/s` at `c=8`, and `13,864 tok/s` at `16K` prefill with zero faults.
- **New community serving presets and 1-bit K-split tuning:** Adds calibrated Muse Glimmer 1.5 30B TP4 and 2xTP2 Native Pool example configs plus a 4-slice `q1` (1-bit) `ktqi` K-split cap from `@goodman-b`, and updates NemoChonk-Nano TP2/TP4 examples to default HEPH `m357`/`m382`.

### Added

- **Radiance `v2.14.0` (Plugin ABI 54) port across build, tooling, and all 24 plugins (PR #684, Closes #682):**
  - Bumped CMake (`find_package(radiance 54)`), Docker (`Dockerfile.overlay`, `tools/smoke_docker_oot.sh`), CI workflows, manifest/config validators (`tools/generate_plugin_manifest.py`, `tools/validate_ci_configs.py`), and docs (`README.md`, `docs/BUILD.md`, `docs/FEATURE_PARITY.md`) to Radiance `v2.14.0` / ABI 54.
  - Added `v2.14.0` pool and adaptive draft-depth keys to `tools/validate_ci_configs.py` (`29` examples, `3` workflows, `28` recipes validated).
- **Calibrated Muse Glimmer TP4 / 2xTP2 Native Pool presets and NemoChonk-Nano HEPH defaults (PRs #675, #680):**
  - Added `examples/museglimmer-1.5-30b-tp4.yaml` and `examples/museglimmer-1.5-30b-2xtp2.yaml` (`PR #680`, `@goodman-b`).
  - Updated `examples/nemochonk-nano-tp2-1m.yaml`, `examples/nemochonk-nano-tp2-640k.yaml`, `examples/nemochonk-nano-tp2-fast.yaml`, and `examples/nemochonk-nano-tp4-allvram.yaml` to default HEPH `m357`/`m382` containers and `expert-split: experts` on TP4 (`PR #675`).

### Performance

- **Capped `q1` (1-bit) `ktqi` K-split at 4 slices (PR #679, `@goodman-b`):**
  - Limited `ktqi` 1-bit (`q1`) K-split to at most 4 slices to avoid over-splitting narrow 1-bit decode GEMMs, backed by 3 host unit tests.
- **DeepSeek-V4.1 ABI 54 `index_score` `keep`/`block` support and `r4d_cliff_rows` parity (PR #685, Closes #683):**
  - Extended `libr4d_deepseek41` `index_score` schema, shape checks, and RDNA 4 kernels with ABI 54 `block` and optional `keep:in?` unkept-block skipping (`rad-schemas` `0` disagree vs stock `v2.14.0`), plus host and GPU tests.
  - Ported `r4d_cliff_rows` grid rounding into `libr4d_qwen4_prefill`.

### Fixed

- **Flattened all 64 OOT prefill GEMM grids for `gfx12` TTMP7 safety and ported `v2.14.0` kernel guards (PR #685, Closes #683):**
  - Converted 2D prefill launch grids to 1D across all 64 prefill GEMM instances in `plugins/ktqi/` (`a8`/`fp8` `gemm` and `gemmd`) and `plugins/libr4d_nemochonk/` (`nemo_gemm_8a8_prefill`), verified `0/64` `ttmp7` instructions in binary ISA output.
  - Ported `v2.14.0` safety guards: `read==fac`/`anc==fac` and `!r4d_contig(acc/init)` checks in `libr4d_nemochonk` `r4d_gdp`, and store-drain `else` branches in `libr4d_deepseek41` and `libr4d_hy4flash` all-reduce kernels.
- **Ported ABI 54 guards and six upstream `v2.14.0` architecture bugfixes (PR #684, Closes #682):**
  - Wired `gdn_kkt_solve` `head_ratio` in `qwen35_ktq` and `qwen4_ktq`, added `rad_build_slot < 0` guards in `nemochonk_ktq`, `nemotron35_decision_ktq`, and `nemotron35_embed_ktq`, added `RAD_OP_OPT` / `rad_decl_op_optional` on optional MoE ops in `rad_block_moe_q_ktq.h`, and synced `dflash_meta_geti("block_size")`, `top_w <= 0` fallback, and `(uint32_t)RAD_F32` in `rad_block_dflash2_ktq.h`.
  - Ported six upstream `v2.14.0` arch fixes: `nemochonk_ktq` `<rad_gdp_anchor.h>` (`tmax=14`), `hyv4flash` drop stale `!l.j_mid` guard before `kv_stage_next()`, `deepseek41_ktq` `Ds41Vision::present(meta)`, `museglimmer_ktq` `rad_ctx_draft_head(ctx)` and short `layer_types` refusal, `gemma4_ktq` `meta_text_geti(..., "draft.")`, and `qwen4_ktq` `num_mtp_layers` fallback.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.14.0` SDK (Plugin ABI 54, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` (`566` files) and `tools/validate_ci_configs.py` (`29` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`24/24` OOT plugins loaded, `0` errors) and `rad-schemas` (`159` shared ops across all `11` kernel plugins vs stock `v2.14.0`, `0` disagree).
  - `tools/spill_audit_oot.py --check --check-scratch --check-waterfall`: `0` spills / `0` private scratch / `0` waterfalls across all `10` pure OOT kernel binaries (`3,384` `ktqi.so`, `441` `ktqi_heph.so`, `993` `libr4d_nemochonk.so`, `616` `libr4d_gemma4.so`, `410` `libr4d_qwen4moe.so`, `266` `libr4d_museglimmer.so`, `244` `libr4d_deepseek41.so`, `48` `libr4d_bailing.so`, `18` `libr4d_ricursive.so`, `10` `libr4d_qwen4_prefill.so`; `libr4d_hy4flash.so` retains only the pre-existing Clang 24 `ar_ihc_junction` SGPR spills).
  - `tools/chain_scalar_audit_oot.py --check`: `3,363` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire; TTMP7 ISA check `0/64` across all `64` prefill GEMMs.
  - `tools/radisa_audit_oot.py`: full 11-binary `gfx1201` suite (`7,165` kernels, `31,723,599/31,723,599` instructions decoded, `0` errors, `0` incomplete; `9/11` binaries `0` warnings).
- **Live RDNA 4 (`gfx1201`) GPU suites and BetterBench `26.12.2.2` verification (`stilldeadcode/radiance:2.14.0`, `2x R9700`, `230 W`):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass (`1,299.7s`, including `ktqi_heph_gpu_test`, `libr4d_nemochonk_gpu_test`, `libr4d_deepseek41_gpu_test`, `libr4d_museglimmer_gpu_test`, `ktqi_rerank`, `ktqi_moe`, `ktqi_twopass`).
  - Muse Glimmer 1.5 30B `v2.3 m545` TP2 (`1M`, `i8` KV, `tp-wire: exact`, `draft-verify: traversal`, `0` errors): `179.3 tok/s` combined decode (`TTFT p50 133 ms`, `update p99 29.6 ms`), `c=1/2/4/8` `164.4 / 282.5 / 366.3 / 411.3 tok/s` (`+2.4% / +10.4% / +5.0%` at `c=1..4` vs `r0.7.13`), `2K..64K` prefill `3,764 / 4,173 / 4,287 / 4,187 / 3,961 tok/s`.
  - Muse Glimmer 1.5 30B `v2.3 m595` TP2 (`1M`, `i8` KV, `tp-wire: exact`, `draft-verify: traversal`, `0` errors): `173.7 tok/s` combined decode (`TTFT p50 137 ms`), `c=1/2/4/8` `152.1 / 258.5 / 337.2 / 400.4 tok/s`, `2K..64K` prefill `3,681 / 4,139 / 4,262 / 4,160 / 3,936 tok/s`.
  - NemoChonk-Nano-95B `m382` (HEPH) TP2 (`1M`, `fp8` KV, `mtp-kv-fp8: true`, `tp-wire: exact`, `draft-verify: traversal`, `draft-depth: adaptive`, `0` faults / `0` errors): `304.9 tok/s` combined decode (`TTFT p50 38 ms`, `update p99 9.9 ms`), `c=1/2/4/8` `289.8 / 443.9 / 599.2 / 800.6 tok/s`, `2K..64K` prefill `11,470 / 13,411 / 13,864 / 13,859 / 13,732 tok/s`.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.14.0`):**
  - Verified on `radiance-ktq-2.14.0-r0.7.15-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@goodman-b](https://git.stilldeadco.de/goodman-b): Capped `q1` (1-bit) `ktqi` K-split at 4 slices with host unit tests (PR #679) and contributed calibrated Muse Glimmer 1.5 30B TP4 and 2xTP2 Native Pool serving presets (PR #680).
- [@keptn42](https://git.stilldeadco.de/keptn42): Ported all 24 plugins, build, tooling, and shared architecture blocks to Radiance `v2.14.0` (Plugin ABI 54) with six upstream architecture bugfixes (PR #684, Closes #682), ported `libr4d_deepseek41` `index_score` `keep`/`block`, `gfx12` TTMP7 1D prefill grids across 64 GEMM instances, and `v2.14.0` kernel safety parity (PR #685, Closes #683), updated NemoChonk-Nano examples to default HEPH `m357`/`m382` (PR #675), verified full host/GPU CTests, ISA/schema audits, and live `v2.14.0` BetterBenches, and packaged `ktq-2.14.0-r0.7.15`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.14...ktq-2.14.0-r0.7.15

## ktq-2.13.0-r0.7.14 (2026-12-28)

> **Hotfix drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and existing legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Fixes a two-card GPU memory fault on NemoChonk-Nano introduced in `r0.7.10`:** Disables the draft-layer weight prefetch that triggered a deterministic device-1 page fault on NemoChonk-Nano (`h382` and other Nano quants) and fixes the ordering of the second draft-layer prefetch so it hides behind the latent all-reduce instead of colliding with the following matrix multiply. Single-stream NemoChonk-Nano decode stays at full speed (`+0.8%` faster than `r0.7.13` in live two-card testing) with no `weight-prefetch: off` workaround needed.
- **Eliminates a four-wave preemption page-fault hazard on INT8 prefill:** Removes the remaining four-wave INT8 prefill matrix variants that ran above 192 registers per thread on RDNA 4 and routes those shapes through the zero-spill eight-wave path (matching the `r0.7.11` fix for FP8 prefill), addressing device-1 memory faults seen on high-batch Muse Glimmer setups.

### Fixed

- **Fixed NemoChonk-Nano MTP weight-prefetch fault and `fc2_ahead` ordering (PR #676, Ref: #672):**
  - Disabled `m.mtp.join_ahead` (`mtp.blk.72.ffn_latent_in.weight`, `2.25 MiB = 0x24000 int4s`) in `plugins/nemochonk_ktq/nemochonk_ktq.cpp`, eliminating the exact `r4dchain_prefetch` launch responsible for the deterministic device-1 bit-44 GPU memory fault (`0x7f -> 0x6f`, `written - pkt == 542`, `[gfxhub] page fault`, `TCP 0x8`, `PERMISSION_FAULTS: 0x3`) reported by `@Hero422` and `chillMute` since `r0.7.10` (`PR #603`).
  - Moved `fc2_ahead.step(c, T)` strictly before `op_lat_gather_ar` / `op_lat_ar` (gated on an active latent all-reduce) in `plugins/nemochonk_ktq/rad_block_latent_moe_ktq.h` and added host regression assertions in `plugins/nemochonk_ktq/tests/nemochonk_ktq_test.cpp`.
  - Verified live on NemoChonk-Nano `h382` TP2 (`2x R9700`): `c=1` `244.0 tok/s` (`+0.8%` vs `r0.7.13` `242.0 tok/s`, avoiding the `-5.8%` `231.4 tok/s` drop of `weight-prefetch: off`) plus a 120s `c=4` `9K`-context soak (`48` requests, `49,152` decode tokens, `~435K` prompt tokens, `0` faults, `0` `dmesg` errors).
- **Removed 4-wave `PWA=1` `ktqi_a8_gemm_64` / `ktqi_a8_gemmd_64` kernels for `gfx1201` CWSR safety (PR #674, Closes #673):**
  - Removed `ktqi_a8_gemm_64_kernel` and `ktqi_a8_gemmd_64_kernel` (`224..226 VGPRs`, `waves_per_eu(6,6)`) in `plugins/ktqi/ktqi_a8_gemm.hip` and `plugins/ktqi/ktqi_a8_prep.hip` and routed all `a8` prefill GEMMs through the zero-spill 8-wave `PWA=2` kernels (`ktqi_a8_gemm_kernel` / `ktqi_a8_gemmd_kernel`), matching the `PR #628` / `PR #643` `gfx1201` CWSR preemption fix and addressing the device-1 fault reported by `gearwave00001` on Muse Glimmer `m595`/`m695` (`8K` batch).
  - Verified `0` `a8_gemm*_64` symbols remaining, bit-identical `bench_twopass` results (`+0.7%` to `+3.4%`), and `0` spills / `0` scratch / `0` waterfalls across all `3,384` `ktqi.so` kernels.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`0` load errors) and `rad-schemas` (`436` shared ops, `0` disagree); `tools/chain_scalar_audit_oot.py --check` (`3,363` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire); `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`3,384/3,384` `ktqi.so` kernels and `6,430/6,430` strict OOT kernels across all `10` pure OOT binaries `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU verification (`stilldeadcode/radiance:2.13.0`):**
  - `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, and live NemoChonk-Nano `h382` TP2 `c=1` A/B + 120s `c=4` `9K`-context soak (`0` faults, `0` `dmesg` errors) pass on AMD Radeon AI PRO R9700.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`):**
  - `ktqi.so` (`3,576` kernels, `0` errors, `0` warnings) and full 11-binary `gfx1201` suite (`7,165` kernels, `0` errors, `0` incomplete; same `6` pre-existing advisory LLVM 24 `[REVIEW]` notices on unmodified `libr4d_hy4flash`/`libr4d_nemochonk` all-reduce kernels).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.14-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Reported the device-1 `r4dchain_prefetch` GPU memory fault dump on NemoChonk-Nano (`Issue #672`, addressed in PR #676).
- `chillMute`: Reported the matching `r0.7.10`..`r0.7.13` `h382` device-1 fault and `dmesg` trace that confirmed the deterministic `0x24000` bit-44 signature (`Issue #672`, addressed in PR #676).
- `gearwave00001`: Reported the device-1 `ktqi_a8_gemmd_64_kernel` fault on Muse Glimmer `m595`/`m695` (`Issue #673`, fixed in PR #674).
- [@keptn42](https://git.stilldeadco.de/keptn42): Isolated `#2484 join_ahead` and fixed `fc2_ahead` placement in `nemochonk_ktq` (PR #676, Ref: #672), removed the 4-wave `PWA=1` `ktqi_a8_gemm*_64` CWSR hazard in `ktqi` (PR #674, Closes #673), verified audits, GPU tests, and live `h382` soak, and packaged `ktq-2.13.0-r0.7.14`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.13...ktq-2.13.0-r0.7.14

## ktq-2.13.0-r0.7.13 (2026-12-28)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and existing legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Fixed a silent `i8` KV-cache accuracy bug on Gemma 4 long-head prefill:** Fixes a GPU warp-shuffle bug that zeroed out key scales on diagonal prefill tiles when using `i8` KV cache on Gemma 4 512-dim full-attention layers. Fresh prefill now matches the reference output cleanly.
- **Smoother short-prompt processing and faster Muse Glimmer attention:** Removes dispatch cliffs for medium-sized prompt batches across Gemma 4 and Muse Glimmer, fits Muse Glimmer attention cleanly into 16 KiB local memory for higher GPU occupancy, and updates the Muse Glimmer TP1 and TP2 example configs to lossless traversal draft verification.
- **Faster concurrent serving on Muse Glimmer and NemoChonk:** Adds faster single-pass INT8 speculative verification for multi-user batches on Muse Glimmer (automatic on mid-bit quants, opt-in via YAML on high-bit quants so default accuracy stays lossless), adds opt-in four-card decode optimizations from `@goodman-b`, and stages multi-user NemoChonk expert activations through L2 cache for higher occupancy.
- **Single-pass INT8 prefill for hybrid `cub` MoE models, fused Gemma 4 logit softcap, and cleaner Hy4.1-Flash MLA overlap:** Brings the fast single-pass INT8 prefill path to routed `cub` MoE experts while keeping token generation in lossless FP16, fuses Gemma 4 output-head softcapping and fleet-wide shared scale tables, standardizes `tip-only` checkpoints across 14 example configs, and overlaps Hy4.1-Flash attention weight loads with kernel chaining.

### Added

- **Muse Glimmer `int8-verify` plugin option and opt-in TP4 decode tuning (PRs #646, #659; Closes #658):**
  - Exposed `int8-verify` (`auto` | `on` | `off`) in `museglimmer_ktq` (`PR #659`), defaulting to `auto` (`on` for `<= 5.10 bpw`, `off` on higher-bit quants) so high-bit tiers stay 100% lossless FP16 during verification while users serving heavy concurrency (`c=4..8`) can opt in via YAML.
  - Added opt-in four-card TP4 decode controls from `@goodman-b` (`PR #646`): `RADIANCE_MUSE_DF2_REPL=1` (replicated DFlash-2 draft step on TP > 1), `RADIANCE_MUSE_AR_HOP1_PF=1` (TP4 all-reduce hop-1 prefetch), `KTQI_TP4_KS_OPT=1` (opt-in LM-head split tuning, default `0` to keep TP1/TP2 neutral), widened bidirectional/rotated gated attention `q_len` from `32` to `64`, and extended opt-in `KTQI_PLAIN_DEC` `cub` coverage to `T <= 32`.
- **Updated Muse Glimmer TP1 and TP2 example configs:**
  - Updated `examples/museglimmer-1.5-30b-tp1.yaml` and `examples/museglimmer-1.5-30b-tp2.yaml` to `v2.3` / `r0.7.13+`, switched both to `draft-verify: traversal`, added `embedding-placement: ram` to `tp1.yaml` and `embedding-placement: vram` to `tp2.yaml`, and documented opt-in `int8-verify: on`.

### Performance

- **Single-pass `cub` `int8_verify` (`T = 18..128`) and `ktqi` prefill cliff smoothing (PRs #659, #667; Closes #658, #661):**
  - Added 1-pass in-register `cub` `nt_pass_i8` (`T = 18..128`, preserving `T <= 17` lossless FP16 for 16-node DFlash-2 tree fusion), fixed `aq_i8` routing through `launch_nt` so `cub` uses the `cub` codebook, and capped `KtqNtPrep` below active `KtqAq` `min_rows` (`PR #659`; live Muse Glimmer `v2.3` TP2 `int8-verify: on` `c=8` `1,387.3 -> 1,540.5 tok/s`, `+11.0%` at identical `98.1%` draft accept).
  - Smoothed `ktqi` prefill dispatch cliffs (`PR #667`): gated `f16_bm128` to `T > 96 && T <= 128`, extended `mad a8g128` `int8_verify` to `M <= 224` (`KTQI_I8V_MAX_ROWS`) while keeping `cub i8g128` `M >= 129` on fast `gemmd`, and routed `a8_launch` `M <= 192` through `PWA=1` (`64x128`) (live TP2 Gemma 4 31B `L=129..192` `-11.4%` to `-17.4%` / `+21.0% tok/s`; Muse Glimmer `v2.3` `L=65..192` `-3.4%` to `-4.5%`).
- **Muse Glimmer 16 KiB LDS attention fit and NemoChonk MXFP4-Up L2 scratch staging (PRs #666, #668; Closes #663, #664):**
  - Overlapped disjoint `s_kv` and `find_tile`/`tpar` scratch inside `union SharedKV` in `plugins/libr4d_museglimmer/r4d_muse_attn_gate.hip` (`16,680 -> 16,384 B`, `4 WGs/WGP` = `+33%` occupancy, `0` kernels `> 16 KiB` in `gpu-lab lds`, `-1.3%` to `-2.9%` paged attention latency at 64K) (`PR #666`).
  - Staged `M = 17..32`, `K >= 768` BF16 activations into L2-resident scratch in `plugins/libr4d_nemochonk/r4d_moe_mxfp4_decode.hip` (`30..54 KiB -> 3.6 KiB` static LDS, `4 WGs/CU`, bit-exact vs LDS fallback; microbench `-22.5%` to `-43.4%` on Nano and `-3.6%` to `-9.7%` on Flash; live NemoChonk-Nano TP2 `c=8` `1,553.8 -> 1,573.6 tok/s`) (`PR #668`).
- **Single-pass `cub` MoE I8 prefill, Gemma 4 fused softcap + fleet `shared_suh`, and Hy4 MLA early weight loads (PRs #652, #653, #654; Closes #648, #649, #650):**
  - Enabled 1-pass fixed-grid `cub -> int8` (`clip = 3.50`, `KTQI_CUB_A8_WS`) WMMA prefill for all routed MoE ops (`gate_up`, `up`, `down`, `down_gather`, ragged, `_mod4`) while keeping MoE decode lossless FP16 (`PR #652`).
  - Wired fused ABI v11 `logit_softcap` into `gemma4_ktq`, rolled out automatic single-plane `ktq.shared_suh` across architecture plugins (fixing `KtqDenseWeight.name` propagation), and standardized `checkpoint-policy: tip-only` across 14 serving YAMLs (`PR #653`).
  - Overlapped `r4d_mla_kv_bf16` early weight loads with `r4d_chain_wait_vec()` guarded by an opaque entry K$ flush (`kvp_chain_karg_ready()`) and added an `ar_ihc_junction` spin deadline (`PR #654`).

### Fixed

- **Fixed silent `i8` K-scale zeroing in Gemma 4 `h512` flash prefill (PR #665; Closes #660):**
  - Hoisted `__shfl(sc_lane, ...)` above the lane-divergent `if (interior)` branch in `plugins/libr4d_gemma4/r4d_g4_attn.hip` (`g4_attn_h512_prefill_v2_body`), cutting standalone FP64 oracle error `138x` (`0.534 -> 0.0020..0.0039`), turning live Gemma 4 31B TP2 `gpu-lab invariance` (`prompt=2000`) from FAIL to PASS (`logprob_delta` `0.5287 -> 0.1204`), and adding 3 diagonal fresh-prefill GPU regression tests.
- **Hardened host/GPU test suites and ASCII release-note tooling (PRs #669, #670):**
  - Updated `ktqi_nt_prep_arch_test.cpp` to verify both `int8_verify == 1` (`min_rows == 18`) and `0` (`min_rows == 129`) on hybrid `cub`+`mad`, sanitized non-ASCII punctuation in `tools/release_notes_draft.py` (`PR #669`), and guarded near-zero BF16 cancellation ULP checks (`|acc32| >= 1e-2`) in `libr4d_nemochonk_gpu_test.hip` (`PR #670`).

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`0` load errors) and `rad-schemas` (`436` shared ops, `0` disagree); `tools/chain_scalar_audit_oot.py --check` (`3,364` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire); `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`6,450/6,450` strict OOT kernels across all `10` pure OOT kernel binaries `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU suites and BetterBench `26.12.2.2` verification (`stilldeadcode/radiance:2.13.0`):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass on AMD Radeon AI PRO R9700.
  - Live `20`-pass `BetterBench 26.12.2.2` on Muse Glimmer 1.5 30B `v2.3 m545` (`230 W`, `i8` KV, `checkpoint-policy: tip-only`, `draft-verify: traversal`, zero prefill env vars, `0` `RAD_E_` errors):
    - TP1 (`256K`, `ram` vision+embed): `109.9 tok/s` combined decode, `c=1/2/4/8` `97.0 / 159.2 / 219.5 / 262.5 tok/s` (`+6.8%` at `c=8` vs `r0.7.12`), `2K..64K` prefill `2,494 / 2,662 / 2,684 / 2,622 / 2,459 tok/s` (`+3.1%` at `64K` vs `r0.7.12`).
    - TP2 (`exact`, `1M`, `vram` vision+embed): `181.8 tok/s` combined decode, `c=1/2/4/8` `160.6 / 255.8 / 348.9 / 418.5 tok/s`, `2K..64K` prefill `3,725 / 4,157 / 4,319 / 4,214 / 3,981 tok/s` (`+9.6%` at `64K` vs `r0.7.12`).
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`):**
  - `11` `gfx1201` kernel binaries, `85` unique ELF objects, `7,185` kernels, `170` functions, `31,890,454/31,890,454` (`100.0%`) instructions decoded, `0` errors, `0` incomplete (`0` warnings across `9/11` binaries including `ktqi.so` with `3,596` kernels and `20,007,776/20,007,776` instructions; `6` advisory LLVM 24 `[REVIEW]` notices on unmodified `libr4d_hy4flash`/`libr4d_nemochonk` all-reduce kernels).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.13-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@goodman-b](https://git.stilldeadco.de/goodman-b): Authored Waves 14-17 Muse Glimmer and `ktqi` TP4 decode optimizations, including opt-in replicated DFlash-2 (`RADIANCE_MUSE_DF2_REPL=1`), TP4 AR hop-1 prefetch (`RADIANCE_MUSE_AR_HOP1_PF=1`), widened gated-attention `q_len` (`32 -> 64`), `cub` `KTQI_PLAIN_DEC` `T <= 32`, and opt-in `KTQI_TP4_KS_OPT` tuning (PR #646).
- [@keptn42](https://git.stilldeadco.de/keptn42): Fixed the Gemma 4 `h512` `i8` KV K-scale diagonal shuffle bug (PR #665, Closes #660); implemented 1-pass `cub` MoE I8 prefill (PR #652, Closes #648), Gemma 4 fused `logit_softcap` + fleet `shared_suh` + 14 `tip-only` YAML updates (PR #653, Closes #649), Hy4 MLA early weight-load overlap + opaque K$ guard (PR #654, Closes #650), 1-pass `cub` `int8_verify` + `museglimmer_ktq` `int8-verify` option (PR #659, Closes #658), Muse Glimmer 16 KiB LDS attention fit (PR #666, Closes #663), `ktqi` prefill cliff smoothing (PR #667, Closes #661), and NemoChonk MXFP4-Up L2 scratch staging (PR #668, Closes #664); reviewed and integrated PR #646; hardened host/GPU tests and release tooling (PRs #669, #670); updated Muse Glimmer TP1/TP2 examples; and verified and packaged `ktq-2.13.0-r0.7.13`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.12...ktq-2.13.0-r0.7.13

## ktq-2.13.0-r0.7.12 (2026-12-28)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and existing legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Restored full prompt-processing speed on newer hybrid KTQ-v1 models:** Newer high-bit models (such as the latest Muse Glimmer 1.5 30B tiers) now use the fast single-pass INT8 prefill path out of the box with no extra environment variables. Prompt processing catches back up to earlier `mad`-based quants across single-card and two-card setups while keeping token generation in lossless FP16.
- **Fixed weight-table load errors on mixed-codebook MoE models:** Fixes a load-time shape mismatch that prevented mixed-codebook MoE layers (such as Hy4.1-Flash hybrid builds) from loading cleanly across all MoE architecture plugins.
- **Zero manual tuning required and full override compatibility:** Default serving configs automatically pick up the faster prefill path, while explicit FP8 and FP16 prefill overrides continue to work unchanged.

### Performance

- **Single-pass fixed-grid `cub` `i8g128` prefill parity (PR #647; Closes #645):**
  - Routed `cub` `i8g128` prefill (`M >= 129`) directly through `a8_launch` in `plugins/ktqi/nt.c` (with matching scratch sizing in `ktqi_nt_scratch`), replacing the two-pass per-128-K scale `fp8_launch` fallback with a 1-pass fixed-grid `cub -> int8` decoder (`KTQI_CUB_A8_INV_W_BITS = 0x57EB`, `clip = 3.50`, 3 packed FP16 ops in `ktqi_fin8<KTQI_DEV_CB_CUB>`, `0/65536` mismatches vs host RNE) and fused `ktqi_a8_gemmd` at full `waves_per_eu(6,6)` across both `NW = 2` and `NW = 3` (`0` VGPR spills, `0` private scratch, `0` waterfalls).
  - Added `r4dchain` wrappers to `ktqi_a8_wdec8_kernel`, `ktqi_a8_gemm_kernel`, and `ktqi_a8_gemm_64_kernel` with `q.chain` propagation in `a8_launch` (`33/33` chained kernels clean).
  - Kept decode and speculative verification (`T <= 128`) in 100% lossless FP16 `cub` and preserved explicit `RADIANCE_KTQ_PREFILL=fp8g128` and `f16` overrides.
  - Verified live on Muse Glimmer 1.5 30B `v2.3 m595` (`cub`, 2x R9700 TP2, `230 W`, `exact`, `i8` KV, `4K` batch, zero env vars): `2K / 4K / 8K / 16K / 32K / 64K` prompt prefill rises from `3,541 / 3,418 / 3,426 / 3,455 / 3,352 / 3,128` to `4,265 / 4,034 / 4,020 / 4,066 / 3,922 / 3,632 tok/s` (`+16.1%` to `+20.4%` vs `r0.7.11`, matching and slightly edging out `v2.2 mad` `3,618 tok/s` at `64K`); TP1 `2K..64K` prefill rises `+10.7%` to `+15.2%` (`2,110 -> 2,335 tok/s` at `64K`).
  - Dual-corpus KLD (`v2.3 m595`, `bf16` KV, `4K` batch): `wikitext-2` `0.001813` (`+0.000240` vs `r0.7.11`, PPL `7.7969` vs `7.7949`); `eval160` `0.018930` (`+0.000555`, PPL `6.6794` vs `6.6863`, max `12.97` vs `15.07`).

### Fixed

- **Fixed mixed `cub`/`mad` MoE `h_rot=0` WTAB weight-table misalignment (PR #656; Closes #655):**
  - Kept `dn[1]` (`down.suh`) in `rad_decl_op()` weight tables when `co.h_rot == 0` in `common/ktq_arch/ktqi_moe_bank.h` and `common/ktq_arch/rad_block_moe_q_ktq.h` (while keeping `issue()` passing `RAD_NONE` when `h_rot == 0`), eliminating `RAD_E_SHAPE` op-layout failures on mixed-codebook MoE layers across all MoE architecture plugins, with a new host regression test in `plugins/ktqi/tests/ktqi_moe_cohort_arch_test.cpp`.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`0` load errors) and `rad-schemas` (`0` disagree); `tools/chain_scalar_audit_oot.py --check` (`3,230` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire); `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`6,098/6,098` strict OOT kernels across all `10` pure OOT kernel binaries `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU suites and hardware gates (`stilldeadcode/radiance:2.13.0`):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass on AMD Radeon AI PRO R9700, plus live TP1 and TP2 `BetterBench 26.12.2.2` verification on Muse Glimmer 1.5 30B `v2.3 m545` (`230 W`, `i8` KV, zero env vars, `0` `RAD_E_` errors).
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`):**
  - `11` `gfx1201` kernel binaries, `85` unique ELF objects, `6,833` kernels, `170` functions, `29,233,881/29,233,881` (`100.0%`) instructions decoded, `0` errors, `0` incomplete (`0` warnings across `9/11` binaries including `ktqi.so` with `3,248` kernels and `17,360,310/17,360,310` instructions; `6` advisory LLVM 24 `[REVIEW]` notices on unmodified `libr4d_hy4flash`/`libr4d_nemochonk` all-reduce kernels).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.12-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://git.stilldeadco.de/keptn42): Implemented the 1-pass fixed-grid `cub` `i8g128` prefill path with `waves_per_eu(6,6)` fused GEMM and kernel-chaining wrappers (PR #647, Closes #645), fixed mixed-codebook MoE `h_rot=0` weight-table alignment across all MoE architecture plugins (PR #656, Closes #655), verified dual-corpus KLD and live TP1/TP2 BetterBench parity, and packaged `ktq-2.13.0-r0.7.12`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.11...ktq-2.13.0-r0.7.12

## ktq-2.13.0-r0.7.11 (2026-12-27)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, HEPH models, and existing legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Up to +28% faster prompt prefill on Muse Glimmer 1.5 30B and +26% on Gemma 4 31B:** Automatically enables INT8 prefill and RDNA 4 dual-issue compilation across all plugins with no manual environment variables needed. Live two-card R9700 64K prefill climbs by `+19.1%` to `+28.9%` on Muse Glimmer (`3,347.9 -> 4,208.1 tok/s` on `m595`; `3,509.1 -> 4,179.9 tok/s` on `m695`) and by `+15.9%` to `+26.1%` on Gemma 4 31B (`2,239.2 -> 2,596.0 tok/s` on `m487`; `2,014.9 -> 2,540.3 tok/s` on `m600`), while reclaiming `1.42 GiB` per card of decode VRAM on Muse Glimmer.
- **Fixed NemoChonk decode corruption when prompt length mod 64 equals 43:** Fixes an uninitialized factor load in the linear-attention single-sequence prefill fast path that corrupted decode state whenever a prompt landed on `43 mod 64` tokens (reported by `@phrost`).
- **Fixed four-card RDNA 4 preemption page faults and added four-card HEPH segment support:** Eliminates a four-card RDNA 4 GPU preemption page fault under overlapped prefill with zero register spills, adds multi-threaded HEPH expert conversion and flexible segment widths (`128` to `2048` columns) for four-card splits, and doubles multi-card output-head span capacity from `16` to `32` tokens.
- **Fused output-head logit softcapping and leaner short-batch attention:** Fuses logit softcapping directly into the FP32 output-head matrix pass so models like Muse Glimmer skip a separate post-pass kernel, and caps split-KV overhead on short decode steps.

### Added

- **Flexible HEPH segment widths (`e2s128..e2s2048`) and multi-threaded `HephPool` conversion (PRs #626, #643 / #630):**
  - Added a persistent worker pool (`HephPool`) in `plugins/ktquant/heph_quant.cpp` for deterministic multi-threaded ring-band `heph_quantize` conversion (`KTQ_HEPH_THREADS` / `OMP_NUM_THREADS`, `PR #626`).
  - Added `e2s128..e2s2048` segment encoding, decoding, and device layout conversion across `common/heph/heph_record.h`, `common/ktq_arch/heph_moe_bank.h`, `plugins/ktqi_heph/heph_rows.cpp`, and `plugins/ktquant/heph_quant.cpp` (`PR #643` / `#630`), preserving `e2s2048` as the default when `heph.json` omits `seg` (`"seg": 0` selects `heph_best_seg`, explicit `128..2048` supported), guarding 2-bit exponent deltas against spread > 3, and passing `seg` explicitly to `exps_table`.
- **Fused `ktqi_dense` FP32 `softcap` epilogue (`KTQI_IFACE_VERSION = 11`) and `KTQ_SKIP_EBLOCK_OP` build option (PR #643 / #629, #638):**
  - Added optional `softcap` (`f64`, ABI v11) to `ktqi_dense` across `epilogue_block` (post-KS), `ktqi_8a8`, and `ktqi_fp8_tile` (refusing non-FP32 outputs with `RAD_E_DTYPE`) and wired `head_softcap_fused` (guarded on `wt_head.is_ktqi`) in `museglimmer_ktq` (`PR #643` / `#638`).
  - Added `-DKTQ_SKIP_EBLOCK_OP=ON` (`OFF` by default) to omit `ktqi`'s 7-param `embed_lookup_eblock` rows when building against third-party SDKs that ship their own (`PR #643` / `#629`).

### Performance

- **Repeatable RDNA 4 VOPD build and core `ktqi` prefill rework (PRs #631, #634; Closes #627, #632):**
  - Auto-enabled `/opt/rocm-repeatable/lib/llvm/bin/clang++` (`RAD_HIP_VOPD_REPEATABLE=ON`) when present so all OOT HIP targets emit repeatable RDNA 4 VOPD dual-issue instructions (`PR #631`).
  - Routed `mad` `i8g128` prefill (`M >= 129`) directly to `a8_launch`, defaulted `f16` body prefill to `i8g128`, wired VOPD `acc_i8_bias()` fold, coalesced 32-`kb` `Sa` LDS preload, bank-free 2-tile Hadamard epilogue, split large-`M` `cub` `wdec` + `(6,6)` `gemm` (`group_m <= 8`), `rintf`-free int8 packing, and dynamic `extern __shared__` sandwich-norm LDS (`PRs #631, #634`).
- **Muse Glimmer 1.5 30B prefill, memory, and decode tuning (PRs #631, #643 / #636; Closes #627):**
  - Capped `libr4d_museglimmer` full-attention (`window=0`) claims at `q_len <= 32`, defaulted `RADIANCE_MUSE_PREFILL_PIPE` off on lossy `wht6` wire, fixed `v.pos`/`v.vcrd` `shape_probe` arena lending (`1.42 GiB/rank` reclaimed), updated TP2 examples to `checkpoint-policy: tip-only` and `max-num-batched-tokens: 8192`, raised `KTQI_SPAN_MAX_ROWS` from `16` to `32`, and capped small-q split-KV splits (`ns <= 8` at `q <= 2`, `ns <= 16` at `q <= 16`) (`PRs #631, #643`).
  - Live `2x R9700 TP2` (`230 W`, `64K` prompt): `m595` `+25.7%` (`3,347.9 -> 4,208.1 tok/s`), `m695` `+19.1%` (`3,509.1 -> 4,179.9 tok/s`), `m650` (`tip-only` `8K`) `+28.9%` (`3,078.0 -> 3,967.0 tok/s`).
- **Gemma 4 31B flagship prefill rework (PRs #639, #642; Closes #635, #640):**
  - Added vectorized RDNA 4 `g4_rope_table`, `g4_qkv_norm_rope_kv` (`6.0x-6.8x` faster than `libgeneric`, zero dead K/V BF16 writeback), chained stock `qkv_norm_rope_kv_store`, `shape_probe_ok = 1` arena lending, metadata-gated single-plane `ktq.shared_suh`, and a zero-spill 16-wave `NS=2 DQ=256 R=128` `h512` flash prefill kernel with SGPR hoisting and `s_q` LDS Q-tail pipelining (`attn_paged_qrow(h512)` `-18.7%` vs `r0.7.10`).
  - Live `2x R9700 TP2` (`230 W`, `64K` prompt): `m487` `+15.9%` (`2,239.2 -> 2,596.0 tok/s`, `tip-only` `8K`: `3,309.9` at `32K` / `2,597.3` at `64K`), `m600-noa8` `+26.1%` (`2,014.9 -> 2,540.3 tok/s`, `+33.5%` at `2K`).

### Fixed

- **Fixed NemoChonk GDP prefill `prompt_tokens % 64 == 43` (`Lc == 1`) state corruption (PR #641; Closes #637):**
  - Guarded `fetch_factors` stride (`step = in ? 32u : 0u`) and Phase 2 `sm.uhi`/`sm.ulo` stores (`if (role * 16 < b.Lc)`) in `plugins/libr4d_nemochonk/r4d_gdp_scan3.h` so `Lc == 1` tail blocks never read uninitialized `Tw` bytes (0 VGPR spills across 989 kernels) and added a 67-case `0xFF` poisoned-scratch GPU regression sweep (`M = 1..64`, `H = 6/10/12`, `M = 1323`) in `libr4d_nemochonk_gpu_test.hip`.
- **Fixed gfx1201 CWSR preemption page fault on 4-wave FP8/I8 GEMM and TP4 `shape_probe` sizing declare (PR #643 / #628, #629):**
  - Routed all `ktqi_fp8_gemm` and `ktqi_fp8_gemmd` launches through the 0-spill 8-wave `PWA=2` kernels instead of 4-wave `PWA=1` kernels, eliminating the gfx1201 CWSR preemption page fault under TP4 overlap streams with `0` VGPR spills (`PR #643` / `#628`).
  - Added the TP4 `shape_probe` sizing-declare regression test (`256/1024/4096` vs `8192`) in `museglimmer_ktq_test.cpp` (`PR #643` / `#629`).

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`, `/opt/rocm-repeatable` LLVM 24 `RAD_HIP_VOPD_REPEATABLE=ON`):**
  - `24/24` shipped OOT plugins + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests + `KTQ_SKIP_EBLOCK_OP=ON` (`ktqi_twopass_host_test` `886` checks) pass; `tools/lint_repo.py --privacy` and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`0` load errors, `ktqquant 0.4.0` advertising `heph`) and `rad-schemas` (`436` shared ops across stock + OOT kernels, `0` disagree); `tools/chain_scalar_audit_oot.py --check` (`3,210` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire); `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`6,060/6,060` strict OOT kernels across all `10` pure OOT kernel binaries `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU suites and hardware gates (`stilldeadcode/radiance:2.13.0`):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass on AMD Radeon AI PRO R9700 (`ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_moe`, `embed_ktqi_gpu_test`, `ktqi_heph_gpu_test`, and all 9 `libr4d_*_gpu_test` suites including the 67-case poisoned-scratch NemoChonk `M % 64 == 43` sweep), plus live `2x R9700 TP2` prefill ladders on Muse Glimmer 1.5 30B and Gemma 4 31B.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`):**
  - `11` `gfx1201` kernel binaries, `85` unique ELF objects, `6,795` kernels, `170` functions, `29,097,782/29,097,782` (`100.0%`) instructions decoded, `0` errors, `0` incomplete (`0` warnings across 9/11 binaries including `ktqi.so`, `ktqi_heph.so`, `libr4d_gemma4.so`, and `libr4d_museglimmer.so`; 6 advisory LLVM 24 `[REVIEW]` notices on unmodified `libr4d_hy4flash`/`libr4d_nemochonk` all-reduce kernels).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.11-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@goodman-b](https://git.stilldeadco.de/goodman-b): Isolated the gfx1201 4-wave `PWA=1` CWSR preemption page fault under TP4 overlap streams (PR #628), added `KTQ_SKIP_EBLOCK_OP` and the TP4 `shape_probe` sizing-declare regression test (PR #629), added flexible `e2s128..e2s2048` HEPH segment support for TP4 width shards (PR #630), raised `KTQI_SPAN_MAX_ROWS` from 16 to 32 with small-q split-KV caps (PR #636), and authored the ABI v11 fused `ktqi_dense` FP32 `softcap` epilogue (PR #638), all integrated with preserved commit authorship in PR #643.
- [@phrost](https://git.stilldeadco.de/phrost): Reported, isolated across all 64 prompt-length residues, and provided a complete reproducer and root-cause analysis for the NemoChonk GDP prefill `prompt_tokens % 64 == 43` (`Lc == 1`) state corruption bug (Issue #637, fixed in PR #641).
- [@keptn42](https://git.stilldeadco.de/keptn42): Implemented multi-threaded `HephPool` conversion (PR #626); fixed the NemoChonk GDP `Lc == 1` uninitialized `Tw` load with a 67-case poisoned-scratch GPU test (PR #641, Closes #637); delivered the repeatable VOPD build and Waves P0-P3 prefill rework across `ktqi`, Muse Glimmer 1.5 30B, and Gemma 4 31B (PRs #631, #634, #639, #642; Closes #627, #632, #635, #640); integrated and hardened community PRs #628/#629/#630/#636/#638 with 0-spill `PWA=2` routing and review fixes (PR #643); and verified and packaged `ktq-2.13.0-r0.7.11`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.10...ktq-2.13.0-r0.7.11

## ktq-2.13.0-r0.7.10 (2026-12-27)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 24 plugins. Replace your plugin folder or tarball and restart. Current KTQ-v1 models, new KTQ-v1-Next HEPH models, and existing legacy EXL3-V3 `.rad` models load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **HEPH routed-expert trellis compression (`2.0` to `4.0` bits) for NemoChonk Nano-95B and Flash-422B:** Adds the new HEPH expert format, importer, and RDNA 4 expert kernels for both NemoChonk Nano-95B and NemoChonk Flash-422B across 1, 2, 4, and 8 cards, cutting routed-expert KL divergence by up to `48%` at equal size (or saving `5.8 GB` at equal quality) while accelerating long-context prefill.
- **Fixed two-card INT8 and FP8 prefill scratch corruption from `r0.7.9`:** Fixes a transient scratch-cache overwrite that corrupted two-piece two-card prefill under INT8 and FP8 runtime prefill modes (such as `NaN` or degraded KL on Qwen 3.8 27B, reported by `@Hero422`).
- **Faster RDNA 4 FlashAttention, decode, and pipelined INT8/FP8 prefill on Muse Glimmer, Gemma 4, and hybrid `cub` models:** Adds 32-wave RDNA 4 WMMA FlashAttention prefill kernels for Muse Glimmer 1.5 30B (up to `1.45x` faster attention prefill, plus `+6.3%` single-user decode `183.6 -> 195.1 tok/s` and `+6.6%` two-user decode `169.4 -> 180.6 tok/s`) and Gemma 4 (up to `2.73x` faster sliding-window prefill at `8K`, plus `-19.3%` four-user and `-26.5%` eight-user max TTFT), software-pipelined two-pass INT8/FP8 prefill matrix kernels with Infinity Cache tile swizzling, and shared single-pass activation quantization across hybrid `cub` and `mad` layers.
- **Faster NemoChonk two-card decode/prefill and four-card multi-user stability:** Fixes a four-card linear-attention scratch buffer crash with multiple concurrent users on NemoChonk, overlaps two-card speculative attention and router exchanges, and keeps Gemma 4 31B two-card `1..8`-user speculative verification chained on fused all-reduce norm kernels.
- **1M-context DeepSeek-V4.1-Flash sparse indexing, Docker 29 overlay builds, and full Radiance 2.13.0 block parity:** Extends fast RDNA 4 sparse attention top-k indexing past `256K` out to `1M+` context with `<= 32 KiB` shared-memory occupancy on DeepSeek-V4.1-Flash, fixes overlay Docker image builds on Docker 29, and completes Radiance 2.13.0 parity and shared kernel-header cleanup across Qwen 3.5, Nemotron-3.5, Hy4.1-Flash, Ripple-65B, Gemma 4, and core MoE/MLP blocks.

### Added

- **HEPH routed-expert kernels, loader, and importer for NemoChonk Nano-95B and Flash-422B (PRs #595, #596, #597, #602, #620; Closes #619):**
  - Added the `heph.d1/mxfp4/e2s2048` record format (`common/heph`), the new `kernels/ktqi_heph.so` RDNA 4 decode and prefill plugin (`24` shipped OOT plugins total), `HephMoeBank` in `nemochonk_ktq`, and `ktqquant` HEPH importer and tooling.
  - Extended `ktqi_heph`, `HephMoeBank`, and `ktqquant` to cover both NemoChonk Nano-95B (`768 x 4096`) and NemoChonk Flash-422B (`1536 x 7168`, lossless subsegment `896/1792/3584` slicing across TP1/2/4/8, all 9 rates `K2.00..K4.00`, and `mtp.blk.*` import).
- **Gemma 4 W8hForm + PLE `KtqAq` and `MoeQKTQ` v2.13.0 parity (PRs #608, #614; Closes #574):**
  - Enabled all `W8hForm` trunk encodings and wired `PLE` `KtqAq` in `gemma4_ktq` (`PR #608`).
  - Ported Radiance `v2.13.0` `MoeQ` parity into `MoeQKTQ` and constrained ragged down codebook selection (`PR #614`).

### Performance

- **NemoChonk TP2 decode and prefill speedups (PRs #598, #603, #612):**
  - Overlapped routing beside the mixer and prefetched next GEMM weights beside decode all-reduce (`nemochonk_ktq`), de-spilled trunk INT8 GEMM, added direct E4M3 sparse attention prefill and counting-based sigmoid router ranking, and tuned `wht6` overlap (`libr4d_nemochonk`, `PR #598` / `#603`).
  - Wired `KtqAq` on the `ktqi` trunk and synced `v2.13.0` `mistrallarge5` parity (`PR #612`).
- **32-wave RDNA 4 WMMA FlashAttention prefill on Gemma 4 and Muse Glimmer (PRs #613, #617, #618; Closes #556, #569):**
  - `libr4d_gemma4` (`PR #613`): Added 32-wave WMMA FlashAttention prefill for `h256`/`h512`: `2,090.1 us` vs `5,700.6 us` (`2.73x`, BF16 KV) and `2,754.8 us` vs `5,279.8 us` (`1.92x`, INT8 KV) at `h=256, win=1024, q=8192`; `1.13x-1.14x` on global `h=512` (`q=2048..8192`); Wave32 `g4_gelu_mul_bf16` up to `2.85x` vs `libgeneric`.
  - `gemma4_ktq` (`PR #618`): Kept TP2 `c=1..8` verify chained on fused all-reduce and raised batch tokens, cutting `c=4` max TTFT `214.1 -> 172.8 ms` (`-19.3%`) and `c=8` max TTFT `237.8 -> 174.8 ms` (`-26.5%`).
  - `libr4d_museglimmer` (`PR #617`): Added 32-wave gated WMMA FlashAttention prefill (`1.45x` global / `1.43x` `win=2048` at `q=2048`, `1.23x` / `1.19x` at `q=8192`) and fixed `gu` prefetch. Live 2x R9700 TP2 on Muse Glimmer 1.5 30B `m695` (`cub` + `i8g128`, `0` `RAD_E_` errors): `c=1` decode `183.60 -> 195.09 tok/s` (`+6.3%`), `c=2` per-user `169.35 -> 180.60 tok/s` (`+6.6%`), `c=4` per-user `101.60 -> 102.62 tok/s` (`+1.0%`), cold prefill `3,347-3,613 tok/s` (`2K..32K`).
- **Pipelined two-pass `ktqi` prefill, hybrid `cub+mad` `KtqAq`, and DeepSeek-V4.1-Flash `1M+` DSA indexing (PRs #604, #607, #611, #616; Closes #567, #572):**
  - Pipelined two-pass `fp8g128`/`i8g128` prefill GEMMs with Infinity Cache tile swizzling and enabled hybrid `cub+mad` `KtqAq` (`PR #616`).
  - Extended fast RDNA 4 DSA `index_topk` past `256K` out to `1M+` context with `<= 32 KiB` LDS on `deepseek41_ktq` / `libr4d_deepseek41` (`PR #611`).
  - Wired `valres` `wt_v` `KtqAq` and `aq_f16` sizing for `i8g128` in `ricursive_ktq` (`PR #604`), and synced `AttnGatedKTQ` / `GdnKTQ` with `v2.13.0` in `qwen35_ktq` (`PR #607`).

### Fixed

- **Fixed `ktqi` two-card INT8/FP8 prefill transient scratch-cache overwrite (PR #622; Closes #621):**
  - Defaulted `KTQI_WCACHE` to `0` (`RadArgs::scratch` is sub-allocated across ops/plugins and two-pass weight decode is already fused in `ktqi_a8_gemmd`/`ktqi_fp8_gemmd`), fixed `wcache_clobber_locked` to invalidate by physical byte-range overlap across all rings when `KTQI_WCACHE=1` is opted in, and added Qwen 3.8 27B sub-allocated bump-ring regression tests in `ktqi_twopass_host_test.c` and `test_twopass.hip`.
- **Fixed NemoChonk TP4 multi-user GDP split-V scratch crash and Docker 29 overlay builds (PRs #593, #594, #603):**
  - Sized the `libr4d_nemochonk` GDP split-V scratch buffer to its final size from the start (`PR #593` / `#603`) and added `USER 0:0` in `Dockerfile.overlay` for Docker 29 builds (`PR #594`).
- **Fixed `nemotron35_ktq` decision head scope and `hyv4flash_ktq` `mtp_couple_propose` / `kv_fp8` (PRs #605, #606; Closes #565, #577):**
  - Kept the Nemotron-3.5 decision head inside `KtqKernelOptsScope` with `ffn-chunk` boundary tests (`PR #605`), and switched `hyv4flash_ktq` to 7-operand `mtp_couple_propose` while reconciling `kv_fp8` behavior (`PR #606`).

### Changed

- **Core block parity and `common/r4d` header consolidation (PRs #609, #610; Closes #570, #575, #581):**
  - Synced `MlpKTQ` / `DFlash2KTQ` with Radiance `v2.13.0`, deduplicated SDK host helpers (`PR #609`), and consolidated duplicate `r4d` headers into `common/r4d/` (`PR #610`).
- **Canonical Forgejo domain update (`git.stilldeadco.de`):**
  - Updated repository URLs, ELF `.comment` metadata, `plugin-manifest.json` generator, CI workflows, release scripts, and docs to `https://git.stilldeadco.de/ktquant/radiance-ktq` and `https://git.stilldeadco.de/radiance/radiance-ro`.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`):**
  - `24/24` shipped OOT plugins (including `kernels/ktqi_heph.so`) + `17/17` isolated `-DKTQ_BUILD_<PLUGIN>=ON` builds + `59/59` (`100%`) `ctest -L host` suites + `104/104` Python tool tests pass; `tools/lint_repo.py --privacy` (`41` Markdown, `563` ASCII/hygiene files clean) and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`0` load errors, `ktqquant 0.4.0` advertising `heph`) and `rad-schemas` (`62` shared ops across stock + OOT kernels, `0` disagree); `tools/chain_scalar_audit_oot.py --check` (`3,163` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire); `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`6,002/6,002` strict OOT kernels across all `10` pure OOT kernel binaries `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU suites and hardware gates (`stilldeadcode/radiance:2.13.0`):**
  - `19/19` (`100%`) `ctest -L gpu` suites pass on AMD Radeon AI PRO R9700, including `ktqi_twopass` (`2,695` checks, `0` failed, with Issue `#621` `cub K=8` scratch-overlap regression) and `ktqi_heph_gpu_test` (`471.06s`, `100%` pass across all 9 rates `K2.00..K4.00` and both Nano-95B `768x4096` and Flash-422B `1536x{896,1792,3584,7168}` geometries), plus live 2x R9700 TP2 Muse Glimmer 1.5 30B `m695` A/B gate (`0` `RAD_E_` errors).
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`):**
  - `11` `gfx1201` kernel binaries (including `ktqi_heph.so`), `84` unique ELF objects, `6,737` kernels, `168` functions, `26,535,602/26,535,602` (`100.0%`) instructions decoded, `0` errors, `0` warnings, `0` incomplete.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.10-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `24` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Authored the HEPH routed-expert record format, RDNA 4 decode and prefill expert kernels (`ktqi_heph`), `nemochonk_ktq` HEPH loader, and `ktqquant` HEPH importer and tooling (PRs #595, #596, #597, integrated in PR #602); fixed the four-card multi-user NemoChonk GDP split-V scratch crash and delivered two-card NemoChonk decode/prefill overlap, de-spilled trunk INT8 GEMM, and `wht6` overlap tuning (PRs #593, #598, integrated in PR #603); fixed Docker 29 `Dockerfile.overlay` root user builds (PR #594); and reported the `r0.7.9` two-card prefill scratch cache corruption under `RADIANCE_KTQ_PREFILL` on Qwen 3.8 27B `cub K=8` (Issue #621).
- [@keptn42](https://codeberg.org/keptn42): Diagnosed and fixed the cross-offset transient `RadArgs::scratch` cache overwrite in `ktqi` prefill (PR #622, Closes #621); extended `ktqi_heph`, `HephMoeBank`, and `ktqquant` to dual-model NemoChonk Nano-95B and Flash-422B across all 9 rates `K2.00..K4.00` (PR #620, Closes #619); added 32-wave RDNA 4 WMMA FlashAttention prefill for Gemma 4 (PR #613, Closes #556) and Muse Glimmer 1.5 (PR #617, Closes #569), pipelined `ktqi` two-pass INT8/FP8 prefill GEMMs with hybrid `cub+mad` `KtqAq` (PR #616), Gemma 4 TP2 `c=1..8` chained verify AR retention (PR #618), and DeepSeek-V4.1-Flash `>256K..1M+` fast DSA `index_topk` (PR #611); completed Radiance 2.13.0 parity and `common/r4d` consolidation across `ricursive_ktq`, `nemotron35_*_ktq`, `hyv4flash_ktq`, `qwen35_ktq`, `gemma4_ktq`, `nemochonk_ktq`, `MoeQKTQ`, `MlpKTQ`, and `DFlash2KTQ` (PRs #604-#610, #612, #614); and integrated, hardware-verified, and packaged `ktq-2.13.0-r0.7.10` (PRs #602, #603).

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.9...ktq-2.13.0-r0.7.10

## ktq-2.13.0-r0.7.9 (2026-12-27)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 23 plugins. Replace your plugin folder or tarball and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **High-rate `cub` trellis codebook (`4.5` to `8.0` bits) with fast RDNA 4 INT8 and FP8 prefill:** Adds end-to-end `cub` codebook support across dense layers, routed MoE experts, reranking heads, and DFlash2 drafters, paired with RDNA 4 two-pass INT8 and FP8 WMMA prefill (`+19%` to `+25%` faster cold prefill than FP16 on 30B-class `cub` models).
- **Major RDNA 4 decode, concurrency, and reranking speedups:** Lifts single-user decode by `+20.3%` (`153.4 -> 184.6 tok/s`), 2-user per-request decode by `+29.8%`, and draft reranking speed by `5.99x` on Muse Glimmer 1.5 30B; improves single-user median decode by `+7.6%` (`151.3 -> 162.8 tok/s`) and 4-user decode by `+24.1%` on Gemma 4 31B; and reaches `251.4 tok/s` single-user decode (`+9.7%`) with `13.4k tok/s` cold prefill on NemoChonk Nano-95B.
- **Hy4.1-Flash 4-GPU TP4 and zero-graph-break Engram rework:** Integrates GPU-direct and pinned-RAM lossless Engram lookups, faster TP4 all-reduce junctions, `< 32 KiB` LDS MLA attention, and single-launch DFly2.1 rank-128 draft logit correction adapted from the Apache-2.0 RadianceTP4-Lab project.
- **Full Radiance 2.13.0 feature parity across all 16 model families:** Brings streamed KV residency, GLP control vectors, quantized Assistant and DFlash2 drafter bodies, speculative tree attention, and multi-card prefill overlap to DeepSeek-V4.1-Flash, NemoChonk, Gemma 4, Muse Glimmer, Qwen 4, Qwen 3.5, Nemotron-3.5, Nemotron-H, Ling/Bailing, and Ripple-65B.
- **Cleaner release packaging and documentation:** Fixes duplicate `ktq-` prefixes in release tarball filenames, refreshes all 27 serving YAML examples and recipes for Radiance 2.13.0, and removes legacy compatibility shims and unused kernels.

### Added

- **Core `ktqi`, `ktq_arch`, and `ktqquant` (`cub` codebook, `i8g128` / `fp8g128` prefill, and ABI 53 parity; PRs #547, #553, #557, #564, #588):**
  - Added `KTQI_CB_CUB` (`K4.500..K8.000`, `1/8`-step rates) across `ktqi` dense, `ktqi_rerank` (`rr_score_cone`), `ktqi_moe` (`gate_up` and `KtqiMoeBank::declare_down_gather`), `ktqquant` (`Name::kDense` and `Name::kMoE` including `blk.*.ffn_*_exps.*` and `mtp.blk.*.ffn_*_exps.*`), and `tools/ktq_recipe_check.py` (`nemochonk`, `hy4`, `deepseek41`, `ministral3`, `mtp.blk.*`).
  - Added RDNA 4 two-pass and fused WMMA `fp8g128` (`ktqi_fp8_wdec`, `ktqi_fp8_gemm`, `ktqi_fp8_gemmd`) and per-128 INT8 `i8g128` (`iu8` `ktqi_i8_gemmd`) prefill paths (`RADIANCE_KTQ_PREFILL=i8g128|fp8g128`), `KtqNtPrep` multi-suh preparation, `KtqAq` `form="f16"` (`allow_f16_weights`) verify-band pre-quantization, `RADIANCE_DFLASH2_QTEMP` coupled DFlash2 proposal temperature override, ABI 53 `meta->options` override parsing (`ktq_kernel_opts_apply_meta`), `MoeQKTQ` `RADIANCE_CALIB_ROWS` / `calib_bf16()` calibration, and `ktqi_moe_ref_dng` / `ktqi_moe_ref_dnrkg` host references.
- **Hy4 / Hy4.1-Flash v2.13.0 and TP4 rework (PRs #550, #562, #587; `RadianceTP4-Lab` Apache-2.0 contributions by Pearcenator, goodman-b, and contributors):**
  - Wired `hyv4flash_ktq` `cub` and `mad` trunk/head/DFly2.1 projections, GPU `embed_eblock_gather` (with `RADIANCE_KTQ_EBLOCK_PLACEMENT=ram|vram|disk` and AVX2 persistent-pool host decode), `libr4d_hy4flash` `r4dchain` DSA kernels, `cub` `hc=4` `moe_ktq_down_gather`, `DFly2.1` `q_split_rope`, `silu_mul_split`, and 1-launch `logits_gemm_k128_scale_add_topk`, `< 32 KiB` LDS `mla_sink`, TP4 `kjRows4=128` `ar_rmsnorm_ihc_junction`, `TailLayout` compaction, `hy4_kv_store_streamed_i8` (`kv_store_streamed` `slot_block`), `rad_decl_op_optional`, `op_norm_front`, and prefill `fold_qrope`.
- **DeepSeek-V4.1-Flash, Gemma 4, NemoChonk, and Muse Glimmer v2.13.0 features (PRs #491, #493, #533, #547, #551, #579, #589, #590, #592):**
  - `deepseek41_ktq` (PR #592): Added `KtqDenseWeight` (`ktqi` `cub`/`mad`, `KtqAq`, `KtqNtPrep`, R16 and 128-row-padded `output.weight`), `KtqHostTable` (`ktq_eblock`, `engram-placement`), GLP fold-site control vectors, and DSpark `draft_coupling`.
  - `gemma4_ktq` & `libr4d_gemma4` (PRs #533, #547, #590): Added quantized `mtp.blk.0..3.*` (`cub`/`mad`), sharded natural-order `cub` heads, TP2 column-sharded `mtp.pre_proj`, `attn_paged_qrow_tree` speculative tree-verify kernels, 2-slice TP prefill overlap for Gemma 4 MoE (`26B-A4B`), and `attn_paged_quant_i8`.
  - `nemochonk_ktq` & `libr4d_nemochonk` (PRs #491, #493, #551, #589): Added `NemoLinKTQ` `ktqi` (`cub`/`mad`) trunk linears, decoupled `WS2`/`WS4`/`WS8` MTP experts, opt-in Asymmetric Ping-Pong TBO, SDSA core KV streaming (`kCoreBlockStream=1`), DFlash2 `repl_layers` for `world>1`, `dsa.n_heads<=64`, and `KtqHostTable` `token_embd.weight`.
  - `museglimmer_ktq` (PR #579): Enabled `RadArchProbe::shape_probe_ok = 1`, unlocked 52-layer `muse_attn_paged_gate_rot` and `muse_attn_paged_gate_tree_rot` fusions on `cub` trunks (`ktq_f16_or_fp8_cb`), and added `qkv_norm_rope_kv_store` fallback.
- **Qwen 3.5, Nemotron-3.5, Nemotron-H, Bailing, and Ricursive v2.13.0 parity (PRs #547, #580, #582, #584, #586, #591):**
  - `qwen35_ktq` & `Dflash2` (PR #591): Added `KtqDenseWeight` (`cub`/`mad` + `KtqAq`/`KtqNtPrep`) and `repl_layers` to shared `Dflash2`, consolidated onto `declare_dflash2_from_meta`, wired `form="f16"` `KtqAq` across Dense/MoE, and updated Dense MTP `draft_depth` to `5`.
  - `nemotron35_{embed,decision}_ktq` (PRs #547, #580): Switched `Ministral3TrunkKTQ` and `pixtral.h` to `attn_dense`, wired `KtqNtPrep` / `KtqAq`, and exported `ffn-chunk` (`8192`).
  - `nemotronh_ktq` (PR #584), `bailing_ktq` (PR #586), and `ricursive_ktq` (PR #582): Wired `KtqNtPrep`, `form="f16"` `KtqAq`, `ar_slots_bounded = 1`, `xp_next` chaining and TP4 `_mod4` width sharding (`nemotronh_ktq`), `int8-verify` and `calib_dir` (`bailing_ktq`), and `df2-repl` + `r4d_chain_wait_vec()` (`ricursive_ktq` / `libr4d_ricursive`).

### Performance

- **Core `ktqi` decode/prefill and `i8g128` verification speedups (PRs #489, #500, #532, #553, #557, #558):**
  - Added persistent ragged MoE, single-launch SSUH, `CBG=2 MT=6` up, 1-WG decode unit table, `T2` `BM=128` two-pass FP16 tile, decoded prefill plane `wcache=1`, `SliceTrim` overlap, `T<=2` wide `hi_rate` and `T<=8` medium `hi_rate` K-splits with `KTQI_PLAIN_DEC=0` default, non-KTQ BF16 `prefetch_beside`, and fast `iu8` `ktqi_i8_gemmd`.
  - Live `2x R9700 TP2 @ 230 W` speedups vs `r0.7.8`:
    - Muse Glimmer 1.5 30B `m595` (`exact`, PRs #500, #501, #532): `ktqi_rerank` `7,722 -> 1,289 us` (`5.99x`), `c=1` decode `153.4 -> 184.6 tok/s` (`+20.3%`), `c=2` per-req `132.8 -> 172.4 tok/s` (`+29.8%`), `8K` cold prefill `3,583.3 -> 3,893.5 tok/s` (`+8.7%`).
    - Muse Glimmer 1.5 30B `m695` `cub` (`wht6` + `i8g128`, PRs #553, #557): `8K` cold prefill reaches `3,812.1 tok/s` (`+25.2%` vs `cub f16`) with `5.74x-7.81x` lower prefill KLD error than `fp8g128`.
    - Gemma 4 31B `m562` (PRs #502, #533, #558, #559): `-131` AQL dispatches/cycle, Wave32 BF16 MVM (`N<=1024` bounded in PR #590) and `gelu_mul`, `24 KiB` 3-split `h512` decode LDS (`q_len<=64`), `c=1` 8-prompt median decode `151.3 -> 162.8 tok/s` (`+7.6%`), pure trunk `c=1` decode `129.3 -> 148.2 tok/s` (`+14.6%`), `c=4` per-req `102.9 -> 127.7 tok/s` (`+24.1%`).
    - NemoChonk Nano-95B `h382` (PRs #489-#493, #534): `c=1` decode `229.2 -> 251.4 tok/s` (`+9.7%`), `c=4` agg `493.3 -> 520.4 tok/s` (`+5.5%`), cold prefill up to `13,406 tok/s` at `8K`.

### Fixed

- **Fixed `ktqi_rerank` TP seam, `qwen35` TP2 embed double-reduce, and `nemochonk` TP SDSA `i8g128` guard (PRs #501, #564, #591):**
  - Clipped `ktqi_rerank` TP seam (`PR #501`, `Closes #495`), skipped `m.embed.op_ar` in `qwen35_ktq::step_pipelined()` for unsharded quantized token tables (`PR #591`), and kept `i8g128` active on `TP>1` SDSA `attn_qkv` (`PR #564`, `Closes #561`).
- **Fixed `qwen4_ktq` MTP `ngroup = hc` and `libr4d_qwen4_prefill` `num_seqs >= 32` chaining gap (PR #583):**
  - Restored `ngroup = hc.hc` in `MtpHcKTQ` / `MtpHcDenseKTQ`, wrapped `r4d_attn_qsa_{pair,quad}_ghq_i8_kernel` with `r4d_chain_wait()` / `r4d_chain_done()` across all `num_seqs`, and raised `qsa_score_bf16_h16` priority to `600`.
- **Fixed `museglimmer_ktq` `cub` attention gate fusion, `libr4d_hy4flash` schema/ISA hygiene, `gemma4_ktq` optional `softcap`, and `KtqAq::issue_rows()` F16 routing (PRs #579, #587, #588, #590):**
  - Enabled `muse_attn_paged_gate_rot` / `tree_rot` on `cub` `attn_output.weight` and raised `cMuseAttnPagedGqa8Full{Bf16,I8}` to `q_len >= 17` (`PR #579`), aligned `libr4d_hy4flash` `kv_store_streamed` `RAD_OPD_INOUT` schema, `r4d_mla_kv_bf16` entry `r4d_chain_wait_vec()`, `merge_sink` partial zero-init, and `ar_ihc_junction` batch-loop guards (`PR #587`), allowed `final_logit_softcapping == 0` in `gemma4_ktq` (`PR #590`), and routed `n < min_rows` to `op_f16` in `KtqAq::issue_rows()` (`PR #588`).
- **Fixed release tarball filename prefix duplication (PR #494):**
  - Stripped duplicate `ktq-` prefix from generated release tarball names.

### Changed

- **Repository documentation refresh, dead-code pruning, and header consolidation (PRs #527-#531, #535-#546, #578, #585, #589, #592):**
  - Refreshed governance docs, `README.md` files, and all 27 `examples/*.yaml` configs for `stilldeadcode/radiance:2.13.0` (ABI 53), pruned superseded HIP kernels (`libr4d_deepseek41`, `libr4d_nemochonk`, `libr4d_hy4flash`) and dead host declarations/shims, and consolidated `libr4d_bailing` / `libr4d_museglimmer` onto `common/r4d/`.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`):**
  - `23/23` shipped OOT plugins + `16/16` isolated `-DKTQ_BUILD_<PLUGIN>=ON` builds + `54/54` (`100%`) `ctest -L host` suites + `103/103` Python tool tests pass; `tools/lint_repo.py --privacy` (`40` Markdown, `539` ASCII/hygiene files clean) and `tools/validate_ci_configs.py` (`27` examples, `3` workflows, `28` recipes) clean; `rad-info --plugins` (`34` overlay / `24` standalone plugins, `0` load errors) and `rad-schemas` (`435` shared ops, `0` disagree); `tools/chain_scalar_audit_oot.py --check` (`2,951` chained kernels, `0` pre-wait/post-acquire `s[0:1]` loads) and `tools/spill_audit_oot.py --check --check-scratch --check-waterfall` (`5,494/5,494` pure OOT kernels `0` spills, `0` private scratch, `0` waterfalls; `0` VGPR spills across `543` `libr4d_hy4flash.so` kernels).
- **Live RDNA 4 (`gfx1201`) GPU suites and hardware gates (`stilldeadcode/radiance:2.13.0`):**
  - `18/18` (`100%`) `ctest -L gpu` suites pass on AMD Radeon AI PRO R9700 (`ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_moe`, `embed_ktqi_gpu_test`, and all `9` `libr4d_*_gpu_test` targets), plus Wave-1/Wave-2/Wave-3 TP2 live serving gates on Muse Glimmer `m595` / `m695 cub`, Gemma 4 31B `m562` / `m600-noa8`, and NemoChonk Nano-95B `h382`.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`):**
  - `10` `gfx1201` kernel binaries, `78` unique ELF objects, `6,229` kernels, `156` functions, `24,524,666/24,524,666` (`100.0%`) instructions decoded, `0` errors, `0` warnings, `0` incomplete.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):**
  - Verified on `radiance-ktq-2.13.0-r0.7.9-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `23` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Implemented the high-rate `cub` codebook (`4.5` to `8.0` bits), RDNA 4 INT8 and FP8 two-pass WMMA prefill, decoded-plane caching, and importer/recipe tooling (PRs #547, #553, #557, #558, #564, #588); delivered RDNA 4 decode, concurrency, reranking, and attention speedups across Muse Glimmer, Gemma 4, and NemoChonk (PRs #489-#493, #500-#502, #532-#534, #551, #559, #590); reworked Hy4.1-Flash for Radiance 2.13.0 and TP4 (PRs #550, #562, #587); brought all 16 model and kernel plugins plus documentation and example configs to Radiance 2.13.0 (ABI 53) parity and pruned unused code (PRs #527-#531, #535-#546, #578-#580, #582-#586, #589, #591, #592); fixed release tarball naming (PR #494); and verified and packaged `ktq-2.13.0-r0.7.9`.
- [Pearcenator](https://github.com/Pearcenator), [goodman-b](https://github.com/goodman-b), and the [RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab) contributors (Apache-2.0): Authored the TP4 Hy4.1-Flash RDNA 4 optimizations (tiled sparse attention scoring, `< 32 KiB` LDS MLA attention, spill-free KV projection and staged expansion, 32 KiB-clamped 4-rank all-reduce junctions, single-launch DFly2.1 logit correction and selection fusions, and AVX2 worker-pool Engram host decoding) adapted into the Hy4.1-Flash and core KTQ plugins (Issue #560, integrated in PR #562).

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.8...ktq-2.13.0-r0.7.9

## ktq-2.13.0-r0.7.8 (2026-12-25)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 23 plugins. Replace your plugin folder or tarball and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Hy4.1-flash DFly2.1 drafter and lossless Engram compression:** Adds Hy4.1-flash DFly2.1 speculative decoding support and Apache-2.0 lossless BF16 Engram table compression (by Dylan Johnston / Dyluhn), cutting Hy4.1-flash Engram storage by ~37 GiB (118 GiB down to 81.1 GiB) with selectable disk or RAM placement.
- **Faster Muse Glimmer padded KTQ heads and hybrid trellis serving:** Adds 128-row padded KTQ language-model head support with zero-all-gather multi-GPU sharding, fused softcap post-processing, and hybrid stock trellis plus KTQ serving on Muse Glimmer and Gemma 4.
- **Fixed long-context MoE prefill graph-replay aborts:** Fixes a live graph-replay crash on 4096-token NemoChonk prefill passes reported by `@Hero422` and eliminates 520 B of latent private scratch in the MoE work-unit setup path.
- **Fixed BF16 sigmoid router detection for expert prefetch:** Fixes expert prefetch misreading BF16 sigmoid router weights as FP32 on NemoChonk Nano (`5.1%` -> `84.7%` prediction accuracy, reported by `@Sergey7210`, ported from `@Hermsi1337`).
- **Opt-in FP8 draft KV sharing, single-GPU test safety, and new Git home:** Adds an opt-in NemoChonk flag to share the FP8 KV cache with the speculative draft head (~7.4% extra KV capacity on 2 cards, requested by `@devmilan`), prevents multi-rank GPU test hangs on single-GPU machines (reported by `@Hero422`), and migrates repository metadata to `git.radiance.stilldeadco.de/ktquant/radiance-ktq`.

### Added

- **Hy4.1-flash DFly2.1 speculative drafter support in `hyv4flash` (PR #480):**
  - Added DFly2.1 draft head support in `plugins/hyv4flash_ktq/hyv4flash_dfly.h` and `hyv4flash.cpp` with canonical `dfly.correct_{embed_norm,hidden_norm,gate,up,down,out}.weight` and `dfly.correct_slot_scale` naming, direct f32 + bf16 logit correction add with fused `cast_row_topk`, `dfly_mtp_fusion="slot0"` default, `text_config.dfly_*` fallback, `k_local % g8 == 0` alignment guard (`K=128` `dfly.correct_out.weight`), `plugins/ktquant/recipes/hy41-flash-ktq.recipe`, and host regression tests in `hyv4flash_test.cpp` and `hyv4flash_claim_test.cpp`.
- **Apache-2.0 `ktq_eblock` lossless BF16 Engram block codec in `ktqi` and `ktqquant` (PR #485, derived from Dylan Johnston / Dyluhn):**
  - Integrated the bit-exact block-packed BF16 host table codec (`common/ktqimport/include/{engram_codec,ktq_eblock,ktq_eblock_codec}.h`), streaming packer (`plugins/ktquant/ktq_eblock_quant.{h,cpp}`), and host lookup kernel `embed_lookup_eblock` (`plugins/ktqi/embed_eblock.{h,cpp}`) with `-o engram-placement=auto|disk|ram` (and `RADIANCE_KTQ_EBLOCK_PLACEMENT`), `ngram_hint` lookahead prefetch, page-alignment tail-lock fix in `Helper::loop()`, `NOTICE` / `CONTRIBUTORS.md` attribution, and `embed_eblock_test` / `ktqquant_test` / `hyv4flash_test` coverage (`~37 GiB` savings on Hy4.1-flash Engram tables).
- **Hybrid `W8hForm::Trellis` (`i8a8h`) and 128-row padded `ktqi` LM head on `museglimmer_ktq` and `gemma4_ktq` (PR #487):**
  - Extended `common/ktq_arch/ktq_dense_op.h` (`ktq_i8_encoding`, `decl_ktq_weight_span`) to accept stock Radiance `W8hForm::Trellis` forms (`u5/u6/u7 tcq=16 tcq_code=mad` under `fwht128`, row-f32 and `group=128` bf16 / `dyn=1`, plus `tcq_rb`) alongside `ktqi`, `IQ8R`, and `BF16`.
  - Added `--set ktq.head_pad=1` / `--set ktq.head_pad_rows=<N>` (`RAD_MAP_PAD` along dim 0, e.g. `202048 -> 202112` or `202240`) on `museglimmer_ktq` with automatic serve-time padded row detection, DFlash-2 `ktqi_rerank` support, and host test coverage in `museglimmer_ktq_test.cpp`.
- **Opt-in `-o mtp-kv-fp8=true` plugin option on `nemochonk_ktq` (PR #476, Closes #455, requested by `@devmilan`):**
  - Added `RAD_OPT_BOOL` option `mtp-kv-fp8` (default `false`) allowing users serving with `--kv-cache-dtype fp8` to keep the MTP SDSA layer on the shared FP8 `kv_sdsa_core` cache even when `mtp.dsa.fp8_kv_cache = 0` (~7.4% extra FP8 KV capacity on TP2, strictly a draft-acceptance tradeoff with zero output quality impact). Added host unit coverage in `nemochonk_ktq_test.cpp` and `nemochonk_ktq_claim_test.cpp` and documented the option in `docs/ENVIRONMENT.md`.
- **NemoChonk Nano `2.13.0` serving configs, `expert-split=auto`, and `plugin-options` validation (PR #472, PR #484):**
  - Registered `expert-split` (`RAD_OPT_ENUM`: `auto|experts|width`, default `auto`) alongside `mtp-kv-fp8` on `nemochonk_ktq.so` so Radiance `2.13.0` option forwarding preserves `RADIANCE_NEMO_WIDTH_SPLIT=1` unless explicitly overridden.
  - Refreshed `examples/nemochonk-nano-tp2-{1m,640k,fast}.yaml` for Radiance `2.13.0` and added top-level and per-model `plugin-options` validation to `tools/validate_ci_configs.py`.

### Performance

- **Zero-`all_gather` TP-sharded natural padded `ktqi` LM head and fused slice-softcap on `museglimmer_ktq` (PR #487):**
  - Natural-order padded `ktqi` heads (`rows=natural`) at `TP > 1` shard `output.weight` across 128-row Hadamard spans via `decl_ktq_weight_span` (`span_lo` forwarded into `decl_ktqi_rerank`), eliminating the full-vocab FP32 `all_gather`, halving per-GPU head VRAM and read bandwidth across all batch sizes `M = 1..max_logit_rows`, and keeping DFlash-2 `ktqi_rerank` sharded with zero overlap.
  - Fused the `[head_col_off, head_col_off + head_vocab)` column slice directly into chained `logit_softcap` whenever `softcap > 0` (both `rows=natural` and `rows=r16`, TP1/TP2/TP4), removing the separate unchained `cast_f32_f32` copy.

### Fixed

- **Prevented single-GPU hangs in multi-rank GPU CTests (PR #475, Closes #474, reported by `@Hero422`):**
  - Guarded multi-rank spin-wait AR test sections across `libr4d_museglimmer_gpu_test.hip`, `libr4d_nemochonk_gpu_test.hip`, `libr4d_deepseek41_gpu_test.hip`, and `libr4d_qwen4moe_gpu_test.hip` to cleanly `[SKIP]` when fewer GPUs are visible than ranks (`ndev < need_ranks`) while still running all single-rank kernel checks, added opt-in override `KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE=1`, and set `GPU_MAX_HW_QUEUES=16` on all four multi-rank GPU CTest targets.
- **Fixed `KtqiMoe` byte-504 graph-replay abort on large MoE prefill passes (PR #478, reported by `@Hero422`):**
  - Moved the SSUH cache invalidation generation counter out of `KtqiMoe.ew_pitch` (byte 504) into a coherent host-mapped word (`KTQI_MOE_SSUH_GEN_IDX`) read on device by `ktqi_moe_units_kernel`, keeping `ew_pitch == 0` for every non-`down_gather` launch at all `M` and issuing SSUH / non-SSUH MoE kernels deterministically across graph capture and replay (eliminating replay aborts on 4096-token NemoChonk draft prefill passes).
  - Switched `ktqi_moe_ssuh_sigs` to `ktqi_karg_cls<Ktqr4dGemm>()` and branchless XOR/OR signature comparison, removing the latent `520 B` private scratch copy and `4` `v_cmpx_eq_u64` sites from `ktqi_moe_units_kernel` (`0` spills, `0` private scratch, `0` waterfalls across all `2,190` `ktqi.so` kernels), and added a `M=4096` NemoChonk prefill reproducer in `ktqi_twopass_host_test`.
- **Fixed BF16 sigmoid router expert-prefetch dtype in `MoeQKTQ` (PR #482, Closes #481, reported by `@Sergey7210`, ported from upstream `StillDeadcode/radiance#1730` by `@Hermsi1337`):**
  - Changed `xp.router_f32` in `common/ktq_arch/rad_block_moe_q_ktq.h` from `xp_sig ? 1 : 0` to `xp_sig && !glm_router.w_bf16 ? 1 : 0` so expert prefetch reads BF16 sigmoid routers (such as NemoChonk Nano) as BF16 instead of FP32 (`5.1%` -> `84.7%` prediction accuracy), and added BF16 and F32 sigmoid router regression checks in `nemochonk_ktq_test.cpp`.

### Changed

- **Repository host migration to `git.radiance.stilldeadco.de` (PR #486):**
  - Updated repository URLs, binary `.comment` identification (`cmake/ktq_binary_ident.cpp.in`), `plugin-manifest.json` generator, `radiance-target.json` (`radiance/radiance-ro`), Forgejo workflows, release/changelog scripts, and documentation to `https://git.radiance.stilldeadco.de/ktquant/radiance-ktq`.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`):**
  - `23/23` shipped OOT plugins rebuilt cleanly and verified via `readelf -p .comment` (`git.radiance.stilldeadco.de/ktquant/radiance-ktq`), `54/54` host unit and ABI 53 claim tests PASS (including `embed_eblock_test`, `hyv4flash_test`, `museglimmer_ktq_test`, and `101/101` Python tool tests), stock `stilldeadcode/radiance:2.13.0` `rad-info --plugins` (`23` OOT plugins loaded, stock retained) and `rad-schemas` (`394` shared ops, `0` disagree), `chain_scalar_audit_oot.py --check` (`2,230` chained kernels, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` (`4,526` kernels across `10` kernel libraries: `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py` (`21` examples, `3` workflows, `28` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Live RDNA 4 (`gfx1201`) GPU suites and hardware gates (`stilldeadcode/radiance:2.13.0`):**
  - `ktqi_gpu_test` (`10.9s`), `ktqi_moe` (`144.8s`, all `36` shared-`suh` checks), and all 4 multi-rank GPU suites (`libr4d_qwen4moe_gpu_test`, `libr4d_deepseek41_gpu_test`, `libr4d_museglimmer_gpu_test`, `libr4d_nemochonk_gpu_test`) verified across 1x RDNA 4 (`4/4` PASS with clean `[SKIP]` on multi-rank, zero hangs), 2x RDNA 4 default (`4/4` PASS), and 2x RDNA 4 + `KTQ_GPU_TEST_ALLOW_OVERSUBSCRIBE=1` (`4/4` PASS).
  - Live RDNA 4 TP1/TP2 Muse Glimmer 1.5 30B gate on PR #487 (`K6.5-r16`/`K7.0-r16` padded `202240` `ktqi` head + hybrid `W8hForm::Trellis` + DFlash-2 `3/3` byte-exact parity, vision, 32K needle, tool calling, `0 RAD_E_`).
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`):** `4,718` kernels, `142` functions, `16,753,338 / 16,753,338` instructions decoded (`100.0%`) across all `10` packaged `gfx1201` kernel libraries, **`0` errors, `0` warnings, `0` incomplete**.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):** verified on `radiance-ktq-ktq-2.13.0-r0.7.8-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `23` OOT plugins active, stock retained, `0` schema disagree, `plugin-manifest.json` validated).

### Contributors
- [@devmilan](https://codeberg.org/devmilan): Analyzed the BF16 MTP SDSA KV cache capacity drop and requested the opt-in FP8 override (Issue #455, implemented in PR #476).
- [Dylan Johnston](https://github.com/Dyluhn) ([Hugging Face](https://huggingface.co/Dyluhn)): Authored the Apache-2.0 `ktq_eblock` lossless BF16 Engram block codec, streaming packer, and `embed_lookup_eblock` host lookup (`-37 GiB` on Hy4.1-flash Engram tables, integrated in PR #485).
- [@Hermsi1337](https://codeberg.org/Hermsi1337): Authored the upstream BF16 sigmoid router expert-prefetch fix (`StillDeadcode/radiance#1730`), ported into `MoeQKTQ` in PR #482.
- [@Hero422](https://codeberg.org/Hero422): Reported and diagnosed the single-GPU multi-rank spin-wait GPU test hangs across `libr4d_museglimmer` and `libr4d_nemochonk` (Issue #474, fixed in PR #475), and reported the live 4096-token NemoChonk prefill `KtqiMoe` byte-504 graph-replay abort (fixed in PR #478).
- [@keptn42](https://codeberg.org/keptn42): Added Hy4.1-flash DFly2.1 drafter support (PR #480), integrated `ktq_eblock` with `Helper::loop()` page-alignment fix and tests (PR #485), added hybrid `W8hForm::Trellis`, 128-row padded `ktqi` LM heads, zero-`all_gather` TP sharding, and fused slice-softcap (PR #487), guarded multi-rank GPU CTests against single-GPU oversubscription (PR #475), added `-o mtp-kv-fp8=true` and `-o expert-split=auto` on `nemochonk_ktq` (PRs #472, #476), fixed `KtqiMoe` byte-504 prefill replay and `ktqi_moe_units_kernel` private scratch (PR #478), ported the BF16 sigmoid router expert-prefetch fix (PR #482), migrated the repository to `git.radiance.stilldeadco.de/ktquant/radiance-ktq` (PR #486), and verified and packaged `ktq-2.13.0-r0.7.8`.
- [@Sergey7210](https://codeberg.org/Sergey7210): Reported and live-verified the BF16 sigmoid router expert-prefetch mismatch on NemoChonk Nano TP1 `expert_tiered` (`5.1%` -> `84.7%` prediction accuracy, Issue #481, fixed in PR #482).

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.13.0-r0.7.7...ktq-2.13.0-r0.7.8

## ktq-2.13.0-r0.7.7 (2026-12-23)

> **Drop-in upgrade for `stilldeadcode/radiance:2.13.0` (Plugin ABI 53):** Targets unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53) across all 23 plugins. Replace your plugin folder or tarball and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Full Radiance 2.13.0 (ABI 53) compatibility:** Rebuilds and verifies all 23 plugins against unmodified `stilldeadcode/radiance:2.13.0` (Plugin ABI 53), preserving full KTQ-v1 and legacy EXL3-V3 `.rad` compatibility with zero model re-conversion.
- **Mistral 5 / NemoChonk 2.13.0 parity (mixed-VRAM splits, pruned models, bounded memory):** Adds uneven per-card VRAM expert splitting for mixed-capacity GPUs, per-layer pruned MoE expert widths, bounded all-reduce scratch memory, and full fallback serving without the NemoChonk delta kernel library (verified live on 2x RDNA 4 at 216.7 tok/s default and 156.6 tok/s with uneven 288/224 expert splits).
- **Multi-model fleet auto-load and Muse-Glimmer tool calling:** Removes restrictive kernel whitelists from all example configs so single-model and multi-model fleets auto-load every plugin cleanly, fixes Muse-Glimmer short-batch attention shadowing, and adds Radiance 2.13.0 Muse-Glimmer tool-choice, parallel tool calling, and shared BF16 DFlash-2 target head support.
- **Faster single-row KTQ decoding and upstream 2.13.0 bugfixes:** Speeds up single-row packed weight decoding by 10.6x single-threaded (75x with 8 threads), fixes an int8 activation row-stride bug reported by `@Hero422` when stacked weights share scale buffers, and syncs upstream DeepSeek-V4.1 vision fusions (-65 launches/image) and Qwen 4 sparse attention precision fixes.

### Added

- **Radiance `v2.13.0` (Plugin ABI 53) port and upstream architecture/kernel syncs (PR #469):**
  - Updated all 23 plugins, CMake targets, Dockerfiles, and release tooling to `stilldeadcode/radiance:2.13.0` (Plugin ABI 53), added `kld-progress` and `per-card-budget` to `tools/validate_ci_configs.py`, updated `deepseek41_ktq` to `<rad_expert_split.h>` (upstream `#1580`), and updated `rad_block_dflash2_ktq.h`, `rad_block_moe_q_ktq.h`, `nemochonk_ktq.cpp`, and `rad_block_attn_qsa_ktq.h` for upstream `#1594` (`rotated_plain_i8_enc`, removed `LinearQ::plain_bf16_view` / `viewed`).
  - Synced `plugins/deepseek41_ktq/ds41_vision.h` with upstream `#1582` (fused ViT residual, SiLU, and merger GELU, `-65` launches/image).
  - Synced `plugins/museglimmer_ktq/rad_museglimmer_chat_ktq.h` with upstream `#1588` (`call_channel_open` / `call_channel_close` for `tool_choice` and `parallel_tool_calls`) and `plugins/museglimmer_ktq/museglimmer_ktq.cpp` with upstream `#1615` (`rad_same_bf16_matrix` shared unsharded BF16 DFlash-2 target head).
- **Mistral 5 / NemoChonk `v2.13.0` parity and pruned per-layer expert widths (PR #470):**
  - Set `RadArchProbe::ar_slots_bounded = 1` (upstream `#1564`), wired uneven `--expert-split` / `--per-card-budget` via `<rad_expert_split.h>` with ragged-probe guard and `-o expert-split=width|experts` + MXFP4 refusal (upstream `#1580`, `#1595`), added per-layer pruned MoE widths (`moe.expert_hidden_dim_per_layer.<L>`) with per-unique-width `egu`/`eff` scratch wires (upstream `#1591`), and added the 128-alignment guard on quantized MTP `eh_proj.weight` (`Ml5Mtp::eh_sharded`, upstream `#1598`).
  - Added stock `libr4d` `2.13.0` fallbacks when `libr4d_nemochonk` is absent: `router_sigmoid_{topk,topk_scatter,gemm_topk_scatter}` with `logit_bias=1` (`#1515`), `wres_read_had_quant_i8g[_dual]` at `group=256` with optional `out.x` omission (`#1516`, `#1595`), TP4 prefill `ar_wres_write` above the oneshot cap, and `NemoChonkRelu2Mlp::can_fuse_act_i8()` fallback for stock `relu2_clamped_had_quant_i8g` at IQ8R `group=256`.

### Performance

- **Bit-exact single-row MAD decode fast path (PR #468):**
  - Added a stack-resident 128x128 single-row decode path in `common/ktqimport/common/ktqi_decode.c` (`ktqi_decode_rows()`) and wired `r16` single-row lookup in `plugins/ktquant/ktq_quant.cpp::decode_i()`, removing modulo divisions, precomputing the f32 MAD LUT, and keeping `0`-bit `memcmp == 0` parity against the full-block oracle (`32.85 -> 3.10 ms`, `10.6x` single-threaded, `75x` with 8 threads).

### Fixed

- **Multi-model fleet auto-load and `libr4d_museglimmer` full-context `q_len` bounds (PR #465, Closes #464):**
  - Bounded `libr4d_museglimmer` full-context `attn_paged` rows (`window=0, causal=1`) to `q_len >= 17` (`gqa=16`) and `q_len >= 9` (`gqa=8`) so stock chained decode wins under `RADIANCE_HOME=/oot:/stock` auto-load, and removed restrictive `server.kernels:` whitelists from all 10 single-model `examples/*.yaml` configs.
- **Stacked-weight shared `suh1 == suh` activation stride mismatch in `ktqi` (PR #467, Closes #466, reported by `@Hero422`):**
  - Aligned `ktqi_mad_launch_t` (`ktqi_mad.hip.h`) and `ktqi_launch_t` (`ktqi_nt.hip.h`) plane-count checks (`suh1 && suh1 != suh ? 2 : 1`) with the device kernels for `a8g128` activations and added GPU regression test Section I (`test_shared_suh_a8`) in `ktqi_gpu_test.hip`.
- **Qwen 4 sparse QSA int8 attention precision and tail scale guard (PR #469):**
  - Synced upstream `#1573` into `plugins/libr4d_qwen4_prefill/r4d_attn_qsa_pair_i8.hip` (`kVBoost = 64.0f` f16 overflow fix, RNE `_Float16` packing instead of RTZ, and `stored_values` tail scale load guard across pair, quad, and split-KV decode kernels).
- **Standalone `libr4d_nemochonk` schema registration (PR #469):**
  - Declared canonical stock `rmsnorm_had_quant_i8g` schema in `plugins/libr4d_nemochonk/r4d_rows.cpp` (`47 -> 48` schemas) so standalone `RADIANCE_HOME` passes `rad-info --plugins` with zero errors.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.13.0` SDK (Plugin ABI 53, `gfx1201`):**
  - `401/401` targets built cleanly (`23/23` shipped OOT plugins verified via `readelf -p .comment`), `53/53` host unit and ABI 53 claim tests PASS (`99/99` Python tool tests, `16/16` isolated plugin builds and host CTests PASS on ABI 53), stock `stilldeadcode/radiance:2.13.0` overlay and standalone `rad-info --plugins` (`23` OOT plugins loaded, stock retained, canonical `ktq` + legacy `exl3` claims active) and `rad-schemas` (`436` shared ops, `0` disagree across all `10/10` OOT kernel libraries and stock `v2.13.0`), `chain_scalar_audit_oot.py --check` `2,230` chained kernels (`1,892` keep `s_dcache_inv`, `338` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py` `4,526` kernels across all `10` kernel libraries (`ktqi.so` `2,190`, `libr4d_nemochonk.so` `882`, `libr4d_qwen4moe.so` `410`, `libr4d_gemma4.so` `270`, `libr4d_deepseek41.so` `258`, `libr4d_museglimmer.so` `230`, `libr4d_hy4flash.so` `212`, `libr4d_bailing.so` `48`, `libr4d_ricursive.so` `18`, `libr4d_qwen4_prefill.so` `8`; `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py` (`21` examples, `3` workflows, `27` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Live RDNA 4 (`gfx1201`) GPU suites and serving gate (`stilldeadcode/radiance:2.13.0`):**
  - `18/18` GPU CTest suites PASS (`ktqi_gpu_test` including new Section I `test_shared_suh_a8`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_ks`, `ktqi_moe`, `embed_ktqi_gpu_test`, and all `9/9` `libr4d_*_gpu_test` suites including `libr4d_museglimmer_gpu_test`, `libr4d_qwen4_prefill_gpu_test`, and `libr4d_nemochonk_gpu_test`).
  - Live 2x RDNA 4 TP2 NemoChonk-Nano-95B serving on `stilldeadcode/radiance:2.13.0`: default TP2 + MTP=3 (`libr4d_nemochonk`, bounded AR slots, `216.7 tok/s`), uneven `expert-split: "288,224"` + MTP=3 (`29.00 / 23.74 GiB`, `156.6 tok/s`), and stock-only fallback without `libr4d_nemochonk` (`0` unresolved bands, `96.3 tok/s`) all PASS.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `10` packaged `gfx1201` kernel libraries:** `71` unique ELF objects, `4,718` kernels + `142` functions (`16,753,392/16,753,392` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete**.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.13.0`):** verified on `radiance-ktq-ktq-2.13.0-r0.7.7-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `23` OOT plugins active, stock retained, `436` shared ops `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Reported the stacked-weight shared-scale int8 activation row-stride mismatch in `ktqi` (Issue #466, fixed in PR #467).
- [@keptn42](https://codeberg.org/keptn42): Ported all 23 plugins and tooling to Radiance `2.13.0` (Plugin ABI 53) with upstream DeepSeek-V4.1, Muse-Glimmer, and Qwen 4 syncs (PR #469), delivered Mistral 5 / NemoChonk `2.13.0` parity including uneven expert splits and pruned per-layer widths (PR #470), added the 10.6x/75x bit-exact single-row MAD decode fast path (PR #468), fixed multi-model fleet auto-load and shared-scale `ktqi` launches (PRs #465 and #467), and verified and packaged `ktq-2.13.0-r0.7.7`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.12.1-r0.7.6...ktq-2.13.0-r0.7.7

## ktq-2.12.1-r0.7.6 (2026-12-22)

> **Drop-in upgrade for `stilldeadcode/radiance:2.12.1` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.12.1` (Plugin ABI 52, also drop-in compatible with `2.12.0`) across all 23 plugins. Replace your plugin folder or tarball and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Built and verified for Radiance 2.12.1 (ABI 52):** Rebuilds and verifies all 23 plugins against unmodified `stilldeadcode/radiance:2.12.1` (Plugin ABI 52; byte-identical SDK headers to `2.12.0`), preserving full KTQ-v1 and legacy EXL3-V3 `.rad` compatibility.
- **Muse-Glimmer-1.5-30B multi-stream speedups and extra KV headroom (+15% faster c=4/c=8 decode, +53K KV tokens on 1 card):** On 2x RDNA 4 (`300 W`) with selective 8-bit activations, generation speeds up by +15.2% aggregate at `c=4` (`437.4 -> 503.7 tok/s`) and +7.6% aggregate / +15.0% per-stream median at `c=8` (`447.5 -> 481.4 tok/s`, `73.9 -> 85.0 tok/s` per stream) with bit-identical greedy output and zero quality regression. Standard 16-bit serving also speeds up across `c=1` (+1.8%), `c=4` (+3.0%), `c=8` (+15.7% per stream), and 64K prefill (+4.3%), while trimming arena and vision VRAM (~340 MiB freed when placing vision weights in RAM, +53.5K KV tokens on 1 card / +19.2K on 2 cards) and aligning DFlash-2 speculation with Radiance 2.12.
- **NemoChonk-Nano-95B and shared MoE speedups (+3% to +4.6% faster prefill, -5.4% shorter c=1 decode):** Contribution by `@Hero422` accelerates 2-card NemoChonk-Nano-95B prompt processing by +2.7% to +4.6% (`2K-32K`: `10.4K-11.8K -> 10.7K-12.3K tok/s` at `210 W`) and shortens generation steps by -5.4% at `c=1` (`10.28 -> 9.72 ms`) and -2.0% at `c=4` and `c=8`, with shared short-batch MoE decode gains benefiting other KTQ MoE models as well.

### Performance

- **NemoChonk TP2 prefill and shared 1-2 row KTQ MoE decode tuning (PR #456, `@Hero422`):**
  - `libr4d_nemochonk`: Added streaming MXFP4 down-projection decode kernel (`<= 12` routed rows, prefetching weights before activations arrive), byte-scale MXFP4 up-projection (`<= 8` rows, 4 WGs/CU), and wider 2-rank WHT6 all-reduce grids (`256` WGs, `32` WGs for latent AR beside the shared expert).
  - `nemochonk_ktq`: Scheduled the prefill MoE router on lane 1 beside the GDP scan.
  - `ktqi`: Optimized 1-2 row MoE decode (`up` and `down`) in shared `ktqi_moe.hip.h` (single activation staging, 4-step weight prefetch, short epilogue), accelerating all KTQ MoE models.
  - Live 2x R9700 (`210 W`, 12 interleaved starts, `nemochonk-nano-tp2-fast.yaml` at 512K): `2K` prefill `10,430 -> 10,706 tok/s` (`+2.7%`), `8K` `11,703 -> 12,276 tok/s` (`+4.6%`), `32K` `11,770 -> 12,292 tok/s` (`+4.5%`), decode step `c=1` `10.28 -> 9.72 ms` (`-5.4%`), `c=4` `16.78 -> 16.53 ms` (`-2.0%`), `c=8` `24.74 -> 24.21 ms` (`-2.0%`), identical outputs.
- **Core `ktqi` dense prefill/verify tuning, SSUH dedup, and `K=6656` LDS sandwich cache (PR #457):**
  - Added wave-ballot SSUH deduplication in `nt_prep`, `nt_prep8`, `nt_prep_multi`, `mad_rows`, and `aq_planes`; raised `kSwCacheMaxK=8192` in `ktqi_aq_rmsnorm_body<SANDWICH>` (keeping Muse-Glimmer `K=6656` fully in LDS for `a8g128`); added decode weight preload, `kRbBias` VOPD fold, `b128` `nt_pass_i8` loads, `DQ` + `r4d_chain_wait` ordering hardening, cliff-padded T2 guard, and tuning knobs (`KTQI_T2_CHUNK_MB`, `KTQI_T2_GROUP`, `KTQI_F16_BM128`, `KTQI_DEC_MIN_BLOCKS`).
- **Muse-Glimmer-1.5-30B rotated fusions, capped `aq_f16` band, VRAM savings, and DFlash-2 parity (PR #458):**
  - Added fused chained kernels in `libr4d_museglimmer`: `muse_attn_paged_gate_rot`, `muse_attn_paged_tree_rot`, `muse_sandwich_norm_rot` (128-bit single-read + FWHT128), and `muse_ar_sandwich_norm_rot` (exact + vectorized WHT6, `kArMaxBlocks2Rank=48`, `float4` gain loads, `s_prev` SSUH dedup, LDS tail staging with `0` SGPR spills).
  - Capped `KtqAq` `form="f16"` to `<= 128` rows (`KTQI_AQ_MIN_ROWS - 1`, saving ~201 MiB arena while preserving decode/verify fusion through `c=8`), moved vision MLP/proj weights into `grp_enc` (~340 MiB VRAM reclaimed with RAM vision placement), synced `rad_block_dflash2_ktq.h` with Radiance `v2.12`, and refreshed `examples/museglimmer-1.5-30b-tp{1,2}.yaml`.
  - Live R9700 (`300 W`, `spec=15`, `draft-coupling: on`, `draft-verify: block`): TP1 `m485` (`f16`, `i8` KV) KV `+53,520` (`+3.0%`), `4K` prefill `+1.8%`, `spec=0 c=1` `+2.5%` (`-0.71 ms`), `spec=15 c=8` `+1.5%` agg / `+3.8%` stream; TP2 `m595` (`f16`, `wht6`) KV `+19,232`, `c=1` `213.1 -> 217.0` (`+1.8%`), `c=4` `453.8 -> 467.2` (`+3.0%` agg / `+5.2%` stream), `c=8` `416.4 -> 425.8` (`+2.3%` agg / `+15.7%` stream), exact `64K` prefill `+4.3%`; TP2 `m555` (selective `a8g128`, `wht6`) `c=4` `437.4 -> 503.7` (`+15.2%` agg), `c=8` `447.5 -> 481.4` (`+7.6%` agg / `+15.0%` stream, `73.9 -> 85.0 tok/s`), bit-identical greedy hashes and `wikitext-2-raw-v1` KLD parity (`mean 0.005640 -> 0.005642`, `top1 97.09% -> 97.09%`, `ppl 7.8169 -> 7.8170`, `RAD_E=0`).

### Fixed

- **`Dockerfile.overlay` compatibility with non-root `stilldeadcode/radiance:2.12.1` base image (PR #461):**
  - Switched only the throwaway staging layer (`AS stage`) to `USER 0` so unpacking and `chown`/`chmod` succeed on `stilldeadcode/radiance:2.12.1` (`USER 65532:65532`) while keeping the final runtime image non-root.

### Changed

- **Target Radiance `v2.12.1` (Plugin ABI 52) sync (PR #459):**
  - Updated `radiance-target.json`, `CMakeLists.txt`, `cmake/KtqOotHelpers.cmake`, Dockerfiles, `.forgejo/workflows/ci.yml`, templates, and release scripts to target stock `stilldeadcode/radiance:2.12.1` (Plugin ABI 52; SDK headers byte-identical to `v2.12.0`).

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.12.1` SDK (Plugin ABI 52, `gfx1201`):**
  - `378/378` targets built cleanly (`23/23` shipped OOT plugins verified via `readelf -p .comment`), `53/53` host unit and ABI 52 claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), stock `stilldeadcode/radiance:2.12.1` `rad-info --plugins` (`23` OOT plugins loaded, stock retained, canonical `ktq` + legacy `exl3` claims active) and `rad-schemas` (`435` shared ops, `0` disagree across all `10/10` OOT kernel libraries and stock `v2.12.1`), `chain_scalar_audit_oot.py --check` (`#1414` CFG) `2,230` chained kernels (`1,892` keep `s_dcache_inv`, `338` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py` `4,526` kernels across all `10` kernel libraries (`ktqi.so` `2,190`, `libr4d_nemochonk.so` `882`, `libr4d_qwen4moe.so` `410`, `libr4d_gemma4.so` `270`, `libr4d_deepseek41.so` `258`, `libr4d_museglimmer.so` `230`, `libr4d_hy4flash.so` `212`, `libr4d_bailing.so` `48`, `libr4d_ricursive.so` `18`, `libr4d_qwen4_prefill.so` `8`; `0` VGPR spills, `0` private scratch, `0` waterfalls; `9/9` pure-OOT libraries `0` SGPR spills), `tools/validate_ci_configs.py` (`21` examples, `3` workflows, `27` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Live R9700 silicon GPU suites, KLD, and BetterBench A/B (`stilldeadcode/radiance:2.12.x`):** `test_twopass --quick` (`644`), `ktqi_gpu_test` (`212/212`), `libr4d_museglimmer_gpu_test` (`49/49`), full-vocab `wikitext-2-raw-v1` KLD parity (`287,883` positions, `0` regression), bit-identical greedy hashes on Muse-Glimmer TP1/TP2 (`300 W`, PR #457 + PR #458), and 12-start interleaved NemoChonk-Nano TP2 A/B (`210 W`, PR #456).
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.12.1` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree across all `10/10` OOT kernel probes), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `10` packaged `gfx1201` kernel libraries:** `71` unique ELF objects (`62` cached), `4,718` kernels + `142` functions (`16,753,331/16,753,331` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete**.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.12.1`):** verified on `radiance-ktq-ktq-2.12.1-r0.7.6-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `23` OOT plugins active, stock retained, `435` shared ops `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Accelerated NemoChonk-Nano-95B TP2 prompt processing (`+2.7%` to `+4.6%`) and short-batch decode (`-5.4%` at `c=1`, `-2.0%` at `c=4`/`c=8`), plus shared 1-2 row KTQ MoE decode speedups across all MoE models (PR #456).
- [@keptn42](https://codeberg.org/keptn42): Delivered the Muse-Glimmer-1.5-30B and core KTQ dense prefill/verify optimization wave (`+15.2%` `c=4` and `+15.0%` per-stream `c=8` decode, `+53K` TP1 KV capacity, DFlash-2 parity, PRs #457 and #458), updated the target SDK to stock Radiance `v2.12.1` (PR #459), and verified and packaged `ktq-2.12.1-r0.7.6`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.12.0-r0.7.5...ktq-2.12.1-r0.7.6

## ktq-2.12.0-r0.7.5 (2026-12-22)

> **Drop-in upgrade for `stilldeadcode/radiance:2.12.0` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.12.0` (Plugin ABI 52) across all 23 plugins. Replace your plugin folder or tarball and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **NemoChonk Wave 4 speedups (+14% faster prompt processing, up to -33% faster TTFT):** Speeds up NemoChonk-Nano-95B prompt processing on 2x RDNA 4 (`230 W`) by +13.9% to +14.7% (`10.6K-11.3K -> 12.1K-12.8K tok/s` across 2K-32K), cuts multi-user time-to-first-token by -32.7% (`c=2`) and -27.5% (`c=8`), boosts `c=8` aggregate throughput by +7.4%, reclaims 61 MiB VRAM per card, and shrinks the NemoChonk kernel binary nearly in half (`34.7 -> 18.3 MiB`).
- **New dedicated Gemma 4 RDNA 4 acceleration plugin (+4.5% faster TP2 decode, -11.5% TP1 TTFT):** Adds a dedicated Gemma 4 delta kernel plugin (`23` plugins total) wired into Gemma 4 dense serving. On Gemma 4 31B (`230 W`), 2-card generation speeds up by +4.3% to +4.6% (`c=1` +3.9% / TTFT -6.3%, `c=2` +4.9% / TTFT -4.9%, prefill +1.5%), while 1-card serving cuts verify dispatches by -26.5%, improves `c=1` TTFT by -11.5%, and lifts `c=8` throughput by +3.7% with 240/240 bit-exact output parity.
- **Core KTQ kernel optimizations and nearly 50% smaller binary (`141 -> 76 MiB`):** Eliminates RDNA 4 2048-wave scheduling cliffs across dense and MoE kernels, adds faster FP16 activation quantization for decode verification, improves medium-batch prefill throughput, and shrinks the core KTQ kernel library from 141 MiB to 76 MiB.
- **DeepSeek-V4.1-Flash recipe, multi-GPU hardening, and Radiance 2.12.0 serving config safeguards:** Adds a validated DeepSeek-V4.1-Flash KTQ-v1 conversion recipe, hardens multi-GPU row caps on TP3/TP4/TP8, and aligns example serving YAMLs for NemoChonk and Muse-Glimmer on stock Radiance 2.12.0.

### Added

- **New `libr4d_gemma4.so` RDNA 4 delta kernel plugin and `gemma4_ktq` wiring (PR #451):**
  - Added `plugins/libr4d_gemma4/` (`23` packaged OOT plugins total) with 6 chained zero-spill RDNA 4 kernel families (`r4d_g4_ar_sandwich.hip`, `r4d_g4_attn.hip`, `r4d_g4_elem.hip`, `r4d_g4_logits_i8.hip`, `r4d_g4_rmsnorm_quant_i8.hip`), schema probe (`libr4d_gemma4_schema_probe.so`), claim test, and live GPU parity suite (`267` op bands active on Gemma 4 31B TP2).
  - Wired `libr4d_gemma4` and `KTQI_AQ_HAS_FORM_F16` `form="f16"` activation quantization into `gemma4_ktq.so`, plus opt-in `RADIANCE_G4_WHT6_OVERLAP=1` (off by default).
- **Validated DeepSeek-V4.1-Flash KTQ-v1 recipe (PR #452, Ref #408):**
  - Added `plugins/ktquant/recipes/deepseek-v4.1-flash-ktq.recipe` and validated all `27` checked-in recipes in CI.

### Performance

- **NemoChonk Wave 4 `v2.12.0` kernel and architecture tuning (PR #449):**
  - Pruned `v2.12.0` stock-duplicated kernels (`libr4d_nemochonk.so` `34.7 -> 18.3 MiB`), hardened kernargs and chain pointers, cached env vars, added Nano GDP `VS=4/8`, row-sharded MTP `eh_proj`, `xp_next` prefetch, and TP8 collective/WHT6 improvements.
  - Live 2x R9700 (`230 W`, `tp-wire: wht6`): **+13.9% to +14.7%** prefill (`2K-32K`: `10.6K-11.3K -> 12.1K-12.8K tok/s`), `c=2` TTFT **-32.7%**, `c=8` TTFT **-27.5%**, `c=8` agg wall **+7.4%**, arena **-61 MiB/card**, `0` `RAD_E_` errors.
- **`ktqi` RDNA 4 2048-wave cliff guards, `form="f16"` `ktqi_actq`, `BM=128` `nt_pass_i8`, and MoE wins (PR #450):**
  - Added 2048-wave cliff guards across dense and MoE kernels, integer-rate VMEM deduplication (`ktqi.so` `141 -> 76 MiB`), `form="f16"` `ktqi_actq` (`KTQI_AQ_HAS_FORM_F16`), 12 KiB LDS sandwich cache, `BM=128` `nt_pass_i8` (`T=65..128`), and MoE wins.
  - Live Gemma 4 31B (`230 W`, PR #450 + PR #451): TP1 verify dispatches `1,055 -> 775` (`-26.5%`), `c=1` TTFT `-11.5%`, `c=8` `+3.7%`; TP2 `wht6` exact decode `+4.3%` to `+4.6%` (`173.8 -> 181.8`, `228.2 -> 238.1`, `152.7 -> 159.5 tok/s`), `c=1` `+3.9%` / TTFT `-6.3%`, `c=2` `+4.9%` / TTFT `-4.9%`, `2K-32K` prefill `+1.4%` to `+1.6%`, `240/240` bit-exact parity.

### Fixed

- **NemoChonk host-pointer safety and legacy MTP stem compatibility (PR #449):**
  - Fixed `nemochonk_ktq` to never dereference device pointer `batch->out_ids` on host, added `resolve_stem()` to keep legacy `mtp.mtp.blk.*` containers 100% load-compatible, and kept `ScopedEnv` toggles dynamic in `libr4d_nemochonk`.
- **DeepSeek-V4.1 `ar_mhc_pcn` row caps and `v2.12.0` example YAML safeguards (PR #452):**
  - Enforced `ar_mhc_pcn` row caps for TP3/TP4/TP8 in `deepseek41_ktq` and aligned NemoChonk and Muse-Glimmer serving YAMLs with `v2.12.0` safeguards.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.12.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `23/23` shipped OOT plugins built cleanly, `53/53` host unit and ABI 52 claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), `23/23` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.12.0` `rad-info --plugins` (`23` OOT plugins loaded, stock retained, canonical `ktq` + legacy `exl3` claims active) and `rad-schemas` (`0` disagree across all `10/10` OOT kernel libraries and stock `v2.12.0`), `chain_scalar_audit_oot.py --check` (`#1414` CFG) `2,165` chained kernels (`1,829` keep `s_dcache_inv`, `336` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py` `4,396` kernels across all `10` kernel libraries (`ktqi.so` `2,126`, `libr4d_nemochonk.so` `880`, `libr4d_qwen4moe.so` `410`, `libr4d_gemma4.so` `270`, `libr4d_deepseek41.so` `258`, `libr4d_hy4flash.so` `212`, `libr4d_museglimmer.so` `166`, `libr4d_bailing.so` `48`, `libr4d_ricursive.so` `18`, `libr4d_qwen4_prefill.so` `8`; `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py` (`21` examples, `3` workflows, `27` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Live R9700 silicon A/B and 2-GPU parity (`230 W`, `stilldeadcode/radiance:2.12.0`):** NemoChonk-Nano-95B TP2 and Gemma 4 31B TP1 + TP2 verified with `0` `RAD_E_` errors and `240/240` bit-exact greedy parity across all PRs (`#449`, `#450`, `#451`).
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.12.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree across all `10/10` OOT kernel probes), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI (`Clang` `6m30s`, `GCC` `7m26s`).
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `10` packaged `gfx1201` kernel libraries:** `71` unique ELF objects, `4,588` kernels + `142` functions (`15,997,223/15,997,223` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete**.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.12.0`):** verified on `radiance-ktq-ktq-2.12.0-r0.7.5-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `23` OOT plugins active, stock retained, `0` schema disagreements, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Delivered the Wave 4 NemoChonk (`+14%` prefill, PR #449) and `ktqi` (`141 -> 76 MiB`, cliff guards, `form="f16"` `ktqi_actq`, PR #450) optimization suites, built the new `libr4d_gemma4.so` RDNA 4 delta kernel plugin and `gemma4_ktq` wiring (PR #451), added the DeepSeek-V4.1-Flash recipe and `v2.12.0` multi-GPU/YAML safeguards (PR #452), and verified and packaged `ktq-2.12.0-r0.7.5`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.12.0-r0.7.4...ktq-2.12.0-r0.7.5

## ktq-2.12.0-r0.7.4 (2026-12-21)

> **Drop-in upgrade for `stilldeadcode/radiance:2.12.0` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.12.0` (Plugin ABI 52). Upgrade Radiance to `2.12.0`, replace your plugin folder or tarball, and restart. Both current KTQ-v1 models and existing legacy EXL3-V3 `.rad` models (such as Hy4-flash) continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Restored legacy EXL3-V3 model compatibility on Radiance 2.12.0:** Reverts the premature breaking cutover from `r0.7.3` so existing pre-KTQ `.rad` models (including Hy4-flash, Ornith-1.5-9B, and Nemotron-3.5-Bolt-E4B) continue to load unchanged throughout the `0.7.x` line alongside all current KTQ-v1 models.
- **Keeps all Radiance 2.12.0 and `r0.7.3` improvements intact:** Includes full Radiance `2.12.0` support across all 22 plugins, unbounded GPU chaining enabled by default, resolved Muse-Glimmer-1.5 chat-template framing, NemoChonk-Flash-422B TP4/TP8 support with automatic dead-neuron compaction, DeepSeek-V4.1-Flash RDNA 4 kernels, and all `r0.7.3` stability and speed fixes.

### Fixed

- **Restore legacy `exl3` / `exl3i` / `exl3.act.*` dual-read compatibility for `0.7.x` (PR #447, Ref #71):**
  - Reverted PR #433 (`27c6686`) across all 12 architecture plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `ricursive_ktq`, `deepseek41_ktq`, `museglimmer_ktq`, `nemochonk_ktq`, `hyv4flash`), `common/ktqimport/`, `common/ktq_arch/`, `ktqi.so` (`EXL3I_MOE_MODE` / `EXL3I_MOE_FORM` fallbacks), `ktqquant.so` (`ktqi`, `exl3i`, `ktq_hpack`), and `tools/ktq_recipe_check.py` / `tools/validate_ci_configs.py`.
  - Deferred the breaking legacy cutover (Issue #71) to `r0.8.0` so remaining pre-KTQ models can be migrated to KTQ-v1 ahead of a planned minor release.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.12.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `384/384` targets built cleanly (`22/22` shipped OOT plugins, `0` HIP kernel changes vs `r0.7.3`), `52/52` host unit and ABI 52 dual-claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), `22/22` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.12.0` `rad-info --plugins` (`22` OOT plugins loaded, stock retained, canonical `ktq` + legacy `exl3` claims active, `ktqquant`: `ktqi exl3i ktq_hpack`) and `rad-schemas` (`434` shared ops, `0` disagree across all `9` OOT kernel libraries and stock `v2.12.0`), `chain_scalar_audit_oot.py --check` (`2,012` chained kernels, `0` violations), `spill_audit_oot.py --check --check-scratch --check-waterfall` (`3,876` pure-OOT kernels `0/0/0` + `212` `libr4d_hy4flash` `0` VGPR/`0` scratch), `radisa_audit_oot.py --strict` (`66` ELF objects, `4,280` kernels + `132` functions, `14,937,805/14,937,805` instructions `100.0%`, `0` errors, `0` warnings, `0` incomplete), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.12.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree across all `9/9` OOT kernel probes), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.12.0`):** verified on `radiance-ktq-ktq-2.12.0-r0.7.4-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `22` OOT plugins active, stock retained, `434` shared ops `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Reverted PR #433 to restore full legacy `exl3`/`exl3i` compatibility across `0.7.x` (PR #447), deferred Issue #71 to `r0.8.0`, and verified and packaged `ktq-2.12.0-r0.7.4`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.12.0-r0.7.3...ktq-2.12.0-r0.7.4

## ktq-2.12.0-r0.7.3 (2026-12-21)

> **Upgrade to `stilldeadcode/radiance:2.12.0` (Plugin ABI 52) + final legacy `exl3` cutover:** Targets unmodified `stilldeadcode/radiance:2.12.0` (Plugin ABI 52). Upgrade Radiance to `2.12.0`, replace your plugin folder or tarball, and restart. All current KTQ-v1 `.rad` models continue to load unchanged. Retired pre-KTQ `exl3` containers are no longer accepted and must be re-converted to KTQ with `rad-convert`.

### Highlights

- **Built for Radiance 2.12.0 with unbounded GPU chaining enabled by default:** Rebuilt and verified all 22 plugins against unmodified `stilldeadcode/radiance:2.12.0` (Plugin ABI 52). Enabling unbounded chaining by default takes full advantage of the lifted Radiance 2.12.0 occupancy cap, and upgrading to Radiance 2.12.0 also resolves the previous Muse-Glimmer-1.5 chat-template leakage issue.
- **NemoChonk-Flash-422B support on 4-card and 8-card rigs:** Adds full TP4 and TP8 serving support with automatic dead-neuron compaction (~15 GiB VRAM reclaimed on TP4, >5,000 tok/s prompt processing and 130 tok/s generation at 210 W) plus clean TP8 startup with 6-bit wire compression (`--tp-wire wht6`).
- **Faster prompt processing and generation across NemoChonk, Muse-Glimmer, Ling, and all MoE models:** Enables lane-1 prefill overlap by default on NemoChonk, expands Muse-Glimmer TP4 and BF16 output-head support, fuses grouped MoE routing for Bailing and Ling, and speeds up MoE prefill and ragged decode across large expert counts.
- **DeepSeek-V4.1-Flash RDNA 4 kernel suite and multi-model stability fixes:** Ships the full DeepSeek-V4.1-Flash RDNA 4 kernel library (22 plugins total), fixes a speculative-decoding graph-replay crash when unloading co-resident models, resolves a NemoChonk prefill normalization shared-memory race, fixes TP4 drafting edge cases, and removes ~3,850 lines of dead kernel code.
- **Breaking change (final legacy cutover):** Removes retired pre-KTQ `exl3` container compatibility with a clear migration error message pointing to `rad-convert`. All current KTQ-v1 models continue to work unchanged.

### Breaking Changes

- **Complete KTQ cutover and remove legacy `exl3` / `exl3i` / `exl3.act.*` dual-read compatibility (PR #433, Closes #71):**
  - Removed all secondary `("<arch>", "exl3")` container claims from every architecture plugin (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `ricursive_ktq`, `deepseek41_ktq`, `museglimmer_ktq`, `nemochonk_ktq`, and `hyv4flash`).
  - Removed legacy `"exl3i"` tensor-encoding dual-read support from `common/ktqimport/`, `common/ktq_arch/`, `ktqi.so` (dense, MoE, rerank, and `embed_ktqi`), and `ktqquant.so` (`rad_quant_count() == 2`: `ktqi` and `ktq_hpack` only).
  - Removed legacy `EXL3I_MOE_MODE` and `EXL3I_MOE_FORM` environment fallbacks from `ktqi.so` (use `KTQI_MOE_MODE` / `KTQI_MOE_FORM` or YAML `plugin-options:`).
  - Removed legacy `exl3i` recipe keyword and `exl3.act.*` override support from `tools/ktq_recipe_check.py` and `tools/validate_ci_configs.py`.
  - Enforced explicit `RAD_E_FORMAT` refusal with a clear migration diagnostic pointing to `rad-convert` on legacy `quant='exl3'` containers, retired `"exl3i"` tensor encodings, and stale `"exl3.act.*"` metadata keys (preventing silent `f16` or `bf16` fallback).
  - **Migration:** Re-convert legacy `.rad` models to KTQ (`ktqi` rules and `ktq.act.*` metadata) with `rad-convert`. Source level directories written by `exllamav3` / `rad-exl3-mix` with `"quant_method": "exl3"` in `config.json` remain permanently supported in `ktqquant.so` and `tools/ktq_level_stamp.py`.

### Added

- **Radiance `v2.12.0` (Plugin ABI 52) target bump and unbounded chaining default (PR #444):**
  - Synchronized all 15 tracked build, CI, Docker, and documentation files to stock `stilldeadcode/radiance:2.12.0` (Plugin ABI 52, including the 4 new `rad_abi_layout_rows.h` entries).
  - Enabled `RADIANCE_CHAIN_UNBOUNDED=1` by default across all 15 OOT chaining helpers (`ktqi`, `libr4d_nemochonk`, `libr4d_museglimmer`, `libr4d_bailing`, `libr4d_deepseek41`) now that Radiance `v2.12.0` removes the 384-wave `chain_room()` cap.
  - Updated `nemotronh_ktq_test.cpp` for stock `v2.12.0` `GlmRouter::step_rows()` row-split prefill routing (`40 -> 80` `all_gather` ops) and removed the resolved Muse-Glimmer-1.5 chat-template entry from `docs/FEATURE_PARITY.md`.
- **NemoChonk-Flash-422B TP4/TP8 architecture, Ragged-KTQ-v1 compaction, and RDNA 4 kernels (PR #420, PR #421):**
  - Added full Flash-422B TP4/TP8 support in `nemochonk_ktq.so`, `libr4d_nemochonk.so`, and `ktqi.so`, including automatic Ragged-KTQ-v1 dead-neuron compaction (`moe_ktq_up_mod4`, `moe_ktq_down_ragged_gather`), TP4/TP8 `n=5632` collectives, TP8 24K one-shot/two-shot AR crossover, and live `gfx1201` Ragged-KTQ-v1 GPU parity tests.
- **DeepSeek-V4.1-Flash RDNA 4 kernel library (`libr4d_deepseek41.so`, PR #415, PR #440, Closes #409):**
  - Ported `libr4d_deepseek41.so` to Plugin ABI 52 (`22` packaged plugins total), shared `common/r4d`, added `libr4d_deepseek41_schema_probe.so` to CPU CI `rad-schemas`, resolved 8-rank collective deadlock, `M <= 64` band, `chain_room` wave overflow, `i32`/`u32` `ds41_ag8_b32`, and SGPR spills, and hardened `libr4d_deepseek41_gpu_test` (`DevBuf::zero` sync + `GPU_MAX_HW_QUEUES=16`).

### Performance

- **NemoChonk Flash-422B and Nano-95B Wave 2 and Wave 3 optimizations (PR #421, PR #424, PR #429, PR #432, PR #435, PR #436, PR #437):**
  - Enabled `RADIANCE_NEMO_PREFILL_OVERLAP=1` by default in `nemochonk_ktq` (PR #437) and sharded SDSA indexer score and select across TP2/TP4/TP8 ranks (`RADIANCE_NEMO_SHARD_DSA=1`, PR #432).
  - Added `ktqi` 1D compact ragged tile worklist (`L05..L30`), default prefill `h_a8=1` for WS and ragged MoE, ragged decode `ksn=2`, and decoupled `KTQI_MOE_H_A8` to prefill-only (PR #424, PR #436).
  - Added WHT6 10 MiB 1-chunk-4K and 64-block non-overlap collectives, Flash GDP `fused22` `VS=4`, GDP-chunk `GVS=auto`, `H=32 BQ=1` sparse MQA, `K=5632` `kpar2 KW=2`, Nano TP2/TP4 collectives and GDP `fused22`, and `r4d_gemm_f32_wmma` cliff-tile early-exit plus stock-vs-OOT A/B benchmark (PR #424, PR #429, PR #435).
- **Muse-Glimmer-1.5 TP4, BF16 head, and stock-WMMA alignment (PR #423, PR #425):**
  - Added chained BF16 `logit_rerank`, mixed-BF16 attention, TP4 AR sandwich, and GQA=8 WMMA (`libr4d_museglimmer.so`), split `gqa=16` window rows, and dropped the scalar `gqa4w` override so stock `v2.12.0` chained WMMA decode wins directly.
- **Bailing / Ling fused grouped sigmoid router GEMM + top-k scatter (PR #430):**
  - Added chained `r4d_router_group_gemm_scatter.hip` (`M <= 64`, 4-wave GEMV + 8-wave split-K WMMA/Ozaki) with 3-tier fallback in `common/ktq_arch/rad_block_moe_q_ktq.h`.
- **Qwen4 / Qwen3.5 parity and pipeline helper port (PR #428):**
  - Added BF16 HyperConn P2P/`_host` GPU parity tests, `qsa_score_bf16_h16` `C_GE("blocks", 1)` + stock-vs-OOT A/B benchmark (`RADIANCE_QWEN4_BENCH_QSA=1`), and `qwen35_ktq` `relay_after_layer` port with host tests.

### Fixed

- **Co-resident multi-model unload `KtqiMoe` byte-504 graph-replay mismatch (PR #438, reported by `@Hero422`):**
  - Zeroed unused `KtqiMoe.ew_pitch` (bytes 504..507) when SSUH is inactive, capped SSUH to `M > 64`, hardened all 46 `ktqi` `hipLaunchKernel` struct packs against uninitialized padding, and added a 512-byte `memcmp` regression test across `rad_plugin_freed()`.
- **NemoChonk TP8 `--tp-wire wht6` startup refusal (PR #439):**
  - Kept stock `"all_reduce"` fallback ops at `exact = 1` when `world_size` is not in `{2, 3, 4, 6}` while keeping fused OOT WHT6 collectives active on TP8, with TP8 host unit assertions.
- **NemoChonk SDSA prefill LayerNorm shared-memory race (PR #421, PR #424, PR #429, Issues #418, #419, reported by `@Sergey7210`):**
  - Added `lds_barrier()` synchronization across SDSA prefill LDS reuse and audited all `libr4d_nemochonk` kernels to `0` unguarded `__syncthreads()`.
- **Upstream `v2.12.0` safety and correctness alignment (PR #425, PR #426, PR #427, PR #434):**
  - Fixed `r4d_chain_done()` to cache `r->ctr` before `__syncthreads()` and ported upstream `#1414` CFG basic-block dataflow + `v_writelane`/`v_readlane` tracking into `tools/chain_scalar_audit_oot.py` (PR #426).
  - Guarded `#1453` prefill overlap router `all_gather` deadlock (`MoeQKTQ::Config::no_router_row_split`), ported `#1538` `> 4 GiB` `b_gram_dne` guard, and added defensive QSA WMMA guard (PR #426).
  - Fixed Muse-Glimmer VCR `isqrt`/zero-rejection bounds, TP4 uneven FFN splits (`5120/5120/4864/4864`), `dflash2_ktq` TP4 `u4` TCQ alignment and `IQR` scalar-table `logit_rerank` gating, `KtqI8In` mixed `IQ8R`+BF16, and stock `act_mul` fallback (PR #425, PR #434).
  - Resolved all 20 `radisa --strict` review warnings in `libr4d_nemochonk` (`r4d_wres_fused.hip`, `r4d_ar_wres_nrank.hip`, PR #427).

### Changed

- **Dead-code and stock-overlap pruning in `libr4d_hy4flash` and `libr4d_ricursive` (PR #431):**
  - Removed `3,853` net lines of dead code and stock-duplicated kernels (`dflash_conv_t4_g16_bf16`, unused 4-rank IHC/AR paths) and added 3 new `libr4d_hy4flash` GPU parity suites.

### Verified

- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.12.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `384/384` targets built cleanly (`22/22` shipped OOT plugins), `52/52` host unit and ABI 52 claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), `17/17` live RDNA 4 GPU CTests PASS with `RADIANCE_CHAIN_UNBOUNDED=1` default (`ktqi` 9/9 including `ktqi_moe` Ragged-KTQ-v1 and `KtqiMoe` byte-504 replay, plus all `8/8` `libr4d_*` suites including `libr4d_deepseek41_gpu_test` and `libr4d_nemochonk_gpu_test`), `22/22` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.12.0` `rad-info --plugins` (`22` OOT plugins loaded, stock retained, `0` legacy `exl3` claims) and `rad-schemas` (`434` shared ops, `0` disagree across all `9` OOT kernel libraries and stock `v2.12.0`), `chain_scalar_audit_oot.py --check` (`#1414` CFG analyzer) `2,012` chained kernels (`1,811` keep `s_dcache_inv`, `201` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `3,876` kernels across all `8` pure-OOT packaged kernel plugins (`ktqi.so` `2,078`, `libr4d_nemochonk.so` `890`, `libr4d_qwen4moe.so` `410`, `libr4d_deepseek41.so` `258`, `libr4d_museglimmer.so` `166`, `libr4d_bailing.so` `48`, `libr4d_ricursive.so` `18`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`212` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py` (`21` examples, `3` workflows, `26` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.12.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree across all `9/9` OOT kernel probes), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `9` packaged `gfx1201` kernel libraries:** `66` unique ELF objects, `4,280` kernels + `132` functions (`14,937,805/14,937,805` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete**.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.12.0`):** verified on `radiance-ktq-ktq-2.12.0-r0.7.3-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `22` OOT plugins active, stock retained, `0` legacy `exl3` claims, `434` shared ops `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Reported and diagnosed the co-resident multi-model unload `KtqiMoe` byte-504 graph-replay mismatch fixed in PR #438.
- [@Sergey7210](https://codeberg.org/Sergey7210): Reported, reproduced, and submitted the initial fix for the NemoChonk SDSA prefill LayerNorm shared-memory race condition on RDNA 4 (Issues #418, #419).
- [@keptn42](https://codeberg.org/keptn42): Ported all 22 plugins to Radiance `v2.12.0` with unbounded GPU chaining by default (PR #444), delivered NemoChonk-Flash-422B TP4/TP8 and Ragged-KTQ-v1 support (PRs #420, #421, #432, #435, #436, #437, #439), completed the final legacy `exl3`/`exl3i` cutover (PR #433, Issue #71), ported `libr4d_deepseek41.so` to ABI 52 (PRs #415, #440), landed Muse-Glimmer, Bailing/Ling, Qwen4/Qwen3.5, and upstream safety fixes (PRs #423-#431, #434, #438), and verified and packaged `ktq-2.12.0-r0.7.3`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.11.0-r0.7.2...ktq-2.12.0-r0.7.3

## ktq-2.11.0-r0.7.2 (2026-12-20)

> **Drop-in upgrade for `stilldeadcode/radiance:2.11.0` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.11.0` (Plugin ABI 52 unchanged from `r0.7.1`). Replace your plugin folder or tarball and restart. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Faster MoE decode across all models and `-53.5 MiB/card` VRAM reclaimed (`ktqi.so`, PR #416):** Optimized `ktqi` MoE decode (`int4` scan, 4-wave `FUSE_ROT`, packed `acc_finalize_w32`) for **`-4.2%` to `-5.6%`** lower kernel time across `M=1..32` (benefiting Qwen 4, NemoChonk, Gemma 4 MoE, Ling, and all KTQ MoE models), added opt-in `KTQI_MOE_UP_RW=64|96|128` (`64` default), and removed `53.5 MiB/card` of unused `h_a8` scratch in `moe.c`.
- **NemoChonk-Nano Round 10 prefill and decode optimizations (`libr4d_nemochonk.so`, `nemochonk_ktq.so`, PR #416):** Added fused 6-bit WHT6 wide-residual TP2 all-reduce (`r4d_ar_wres_wht6.hip`, `+213 tok/s` prefill), opt-in lane-1 prefill overlap (`RADIANCE_NEMO_PREFILL_OVERLAP=1`, `+457 tok/s` prefill), `mqa_attn_sparse` fused `o_q`, 8-wave `64x64` FP8 WMMA `dsa_token_score` `bs16_fast`, chained `gemm_nt_q_relu2_had_i8g`, 64-WG `gdp_update`, 66-WG `ple_conv` with fast SiLU, `moe_mxfp4_down_decode` activation prefetch (`-4.1%`) + fast tanh, `RAD_LINK_ENDED` decode ARs, and tuned `examples/nemochonk-nano-tp2-fast.yaml` (`draft-depth-max: 4`, `draft-depth-stop: 0.30`). Live 2x RDNA 4 TP2 (`300 W`, `1M` all-VRAM, stock `stilldeadcode/radiance:2.11.0`) reaches **`250.4 tok/s`** BetterBench `b=1` (`720.8 tok/s` `c=8`) and **`+5.7%` to `+6.6%`** faster cold prefill (`8K: 13,605`, `16K: 13,410`, `64K: 12,857`, `128K: 12,277 tok/s`).
- **DeepSeek-V4.1-Flash correctness, `IQR`/`IQ8R`, and TP8 collective fixes (`deepseek41_ktq.so`, PR #414, Closes #407):** Added full `IQR`/`IQ8R` dense and 64-row sliced output-head support, fixed uneven TP4/TP8 shared-expert sharding (`n_ff_shared_all`), fixed TP4/TP8 `m.zero` collective deadlock and rotary table guards, added missing `m.bpos` liveness read edges, fixed `shape_probe` indexer shrinking, ported stock `v2.11.0` `comp_w` BF16 and DSpark parity, and corrected `docs/FEATURE_PARITY.md` and `docs/ENVIRONMENT.md`.
- **Full 8-library CPU CI `rad-schemas` coverage and helper cleanup (Closes #403):** Wired `libr4d_museglimmer_schema_probe.so` and new `libr4d_hy4flash_schema_probe.so` into CPU CI `rad-schemas` (covering all `8/8` OOT kernel libraries), tracked `plugins/museglimmer_ktq/CMakeLists.txt` in `bump_radiance_version.py` and `lq_ggml_planes.{h,cpp}` in `radiance-target.json`, pruned unused `ssuh_host_dev`/`out_host_dev` params in `ktqi_moe.hip.h`, and deduplicated `dflash_fuse_multi_gemm_on()`.
- **Clean RDNA 4 binary and live GPU verification across all 21 shipped OOT plugins:** Verified `0` errors and `0` warnings across all `3,470` packaged `gfx1201` kernels (`12,480,215/12,480,215` instructions decoded, `100.0%`), `1,620` chained kernels with `0` violations, `2,992` pure-OOT kernels with `0` spills / `0` scratch / `0` waterfalls, `51/51` host CTests, `16/16` live RDNA 4 GPU CTests, and `421` shared ops with `0` schema disagreements.

### Known Issues

- **Muse Glimmer 1.5 chat-template / multi-channel framing on stock Radiance `v2.11.0`:** Unmodified `stilldeadcode/radiance:2.11.0` lacks the upstream Muse Glimmer multi-channel chat-template fix tracked in [StillDeadcode/radiance#1433](https://codeberg.org/StillDeadcode/radiance/pulls/1433) and [StillDeadcode/radiance#1473](https://codeberg.org/StillDeadcode/radiance/issues/1473), so raw channel tags can leak into chat replies. `radiance-ktq` stays 100% pure out-of-tree against stock `stilldeadcode/radiance:2.11.0`; this will resolve automatically once upstream ships the chat-template fix in a Radiance release.

### Performance
- **`ktqi` MoE decode optimization and scratch reclamation (PR #416):**
  - Optimized MoE decode (`int4` scan, 4-wave `FUSE_ROT`, packed `acc_finalize_w32`), cutting `test_moe` kernel time by `-4.2%` to `-5.6%` across `M=1..32`.
  - Added opt-in `KTQI_MOE_UP_RW=64|96|128` (`64` default) and removed `53.5 MiB/card` of dead `h_a8` scratch in `plugins/ktqi/moe.c`.
- **NemoChonk-Nano Round 10 prefill and decode optimizations (PR #416):**
  - Added fused 6-bit WHT6 wide-residual TP2 AR kernels (`plugins/libr4d_nemochonk/r4d_ar_wres_wht6.hip`, `+213 tok/s` prefill), 8-wave `64x64` FP8 WMMA `dsa_token_score` `bs16_fast` (`r4d_dsa_score_prefill.hip`), `mqa_attn_sparse` fused `o_q`, chained `gemm_nt_q_relu2_had_i8g`, 64-WG `gdp_update`, 66-WG `ple_conv` with fast SiLU, `moe_mxfp4_down_decode` activation prefetch (`-4.1%`) + fast tanh, and `RAD_LINK_ENDED` decode ARs (`libr4d_nemochonk`: `40` schemas, `97` kernels, `0` spills).
  - Wired WHT6 wide-residual AR, opt-in `RADIANCE_NEMO_PREFILL_OVERLAP=1` (`+457 tok/s` prefill), `RADIANCE_NEMO_SDSA_STOCK_PF=1`, and `sdsa_dense_prep` in `tail1`/`pruned` in `nemochonk_ktq`.
  - Updated `examples/nemochonk-nano-tp2-fast.yaml` with `draft-depth-max: 4`, `draft-depth-stop: 0.30`, and `RADIANCE_NEMO_PREFILL_OVERLAP=1` guidance (`tp2-1m.yaml` and `tp2-640k.yaml` keep balanced `3 / 0.45` defaults).
  - Live 2x RDNA 4 TP2 on unmodified `stilldeadcode/radiance:2.11.0` (`300 W`, `tp-wire: wht6`, `1M` all-VRAM): BetterBench 26.12.2.2 `250.4 tok/s` combined `b=1` (`720.8 tok/s` `c=8`), cold prefill ladder `4K: 13,300` (`+6.4%`), `8K: 13,605` (`+6.6%`), `16K: 13,410` (`+6.5%`), `64K: 12,857` (`+5.7%`), `128K: 12,277 tok/s` (`+5.7%`).

### Fixed
- **DeepSeek-V4.1-Flash architecture, `IQR`/`IQ8R`, TP8 collective, and `v2.11.0` parity fixes (PR #414, Closes #407, Ref #398, Ref #408):**
  - Added full `IQR`/`IQ8R` dense projections, 64-row sliced output head, `m.gr > 1` `L.o_a` group handling, `token_embd` encoding guard, and null-weight checks in `plugins/deepseek41_ktq/deepseek41_ktq.cpp`.
  - Set `s.cfg.n_ff_shared_all = c.n_ff` and cleared `h.q`/`h.s` on non-MXFP4 layers so KTQ and `IQ8R`/`IQR` shared experts work on uneven TP4/TP8 slices.
  - Fixed TP4/TP8 `m.zero` `ar_pcn_a`/`ar_gpcn_a` collective deadlock, guarded rotary tables with `!m.zero`, added missing `m.bpos` read edges on `k_f`/`k_rope`/`l_f`/`l_rope`, switched `L.i_keep_g`/`L.i_sel_g` to `RAD_RANGE("numel", ...)` for clean `shape_probe` shrinking, ported stock `v2.11.0` `comp_w` BF16 and DSpark updates, added comprehensive host unit tests (`deepseek41_ktq_test.cpp`), and corrected `docs/FEATURE_PARITY.md` and `docs/ENVIRONMENT.md`.

### Changed
- **CI schema-probe coverage, version/drift tracking, and helper cleanup (Closes #403):**
  - Added `libr4d_hy4flash_schema_probe.so` and wired both `libr4d_hy4flash_schema_probe.so` and `libr4d_museglimmer_schema_probe.so` into `.forgejo/workflows/ci.yml` `rad-schemas` (`8/8` OOT kernel libraries covered on CPU CI).
  - Tracked `plugins/museglimmer_ktq/CMakeLists.txt` in `tools/bump_radiance_version.py` and `plugins/deepseek41_ktq/ggml/lq_ggml_planes.{h,cpp}` in `radiance-target.json` `vendored_headers`.
  - Removed unused `ssuh_host_dev` and `out_host_dev` parameters in `plugins/ktqi/ktqi_moe.hip.h`, deduplicated `dflash_fuse_multi_gemm_on()` in `common/ktq_arch/rad_block_dflash2_ktq.h`, and documented `ktq_kernel_opts.h` trunk defaults for `nemochonk_ktq` and `deepseek41_ktq`.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.11.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `353/353` targets built cleanly, `51/51` host unit and ABI 52 claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), `16/16` live RDNA 4 GPU CTests PASS (`ktqi` 9/9 including `ktqi_moe`, `libr4d_nemochonk_gpu_test` including all Round 10 WHT6 AR / `dsa_token_score` / `gdp_update` / `ple_conv` / MXFP4 kernels, `libr4d_museglimmer_gpu_test` all 29 kernels, plus all 5 other `libr4d_*` suites), `21/21` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.11.0` `rad-info --plugins` (`21` OOT plugins loaded, stock retained) and `rad-schemas` (`421` shared ops, `0` disagree across all `8` OOT kernel libraries and all stock `v2.11.0` kernel libraries), `chain_scalar_audit_oot.py --check` `1,620` chained kernels (`1,514` keep `s_dcache_inv`, `106` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,992` kernels across all `7` pure-OOT packaged kernel plugins (`ktqi.so` `2,078`, `libr4d_qwen4moe.so` `410`, `libr4d_nemochonk.so` `320`, `libr4d_museglimmer.so` `132`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`286` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py` (`20` examples, `3` workflows, `26` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.11.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree across all `8/8` OOT kernel probes), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`) across all `8` packaged `gfx1201` kernel libraries:** `55` unique ELF objects, `3,470` kernels + `110` functions (`12,480,215/12,480,215` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (including `--strict` PASS across all `7` pure-OOT libraries: `48` objects, `3,184` kernels, `96` functions, `11,593,397/11,593,397` instructions, `0` errors, `0` warnings).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.11.0`):** verified on `radiance-ktq-ktq-2.11.0-r0.7.2-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `21` OOT plugins active, stock retained, `421` shared ops `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Delivered the Round 10 `ktqi` MoE decode and NemoChonk-Nano prefill/decode optimization wave (PR #416), resolved the DeepSeek-V4.1-Flash `IQR`/`IQ8R`, TP8 collective, `m.bpos`, and `v2.11.0` parity audit findings (PR #414, Issue #407), completed Issue #403 8-library CI schema-probe coverage and helper cleanup, tuned `nemochonk-nano-tp2-fast.yaml`, and verified and packaged `ktq-2.11.0-r0.7.2`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.11.0-r0.7.1...ktq-2.11.0-r0.7.2

## ktq-2.11.0-r0.7.1 (2026-12-20)

> **Drop-in upgrade for `stilldeadcode/radiance:2.11.0` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.11.0` (Plugin ABI 52 unchanged from `r0.7.0`). Replace your plugin folder or tarball and restart. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Major Meta Muse Glimmer 1.5 RDNA 4 optimization wave (`libr4d_museglimmer.so`, `museglimmer_ktq.so`, `ktqi.so`, PR #391, PR #402):** Moved all 57 Muse Glimmer attention layers onto chained zero-spill split-KV and `v_wmma_f32_16x16x16` `GQA=16` kernels with fused sigmoid gating, added precomputed RoPE tables, wave-packed QK-norm/RoPE/KV, 128-bit register-staged TP2 AR-sandwich collectives with ABI 52 early link-gate release, chained persistent-WMMA logits+softcap, 2-lane TP prefill overlap, row-sharded int8 `dflash.fc.weight` (`-110.5 MiB`/card at TP2), opt-in lossless 16-node DFlash-2 tree verification (`RADIANCE_MUSE_DRAFT_TREE=1`), narrow-N `ktqi` `ks_slices` tuning plus chained single-read multi-`suh` `ktqi_nt_prep`, and selective `a8g128` conversion recipes (`S1`/`S2`).
- **NemoChonk-Nano Round 9 decode and prefill optimizations (`nemochonk_ktq.so`, `libr4d_nemochonk.so`, PR #406):** Added fused prefill wide-residual `wres_write_read*` with nontemporal streaming (`S >= 24 MiB`) and exact `ARC2`, packed 3840-element TP2 all-reduce (`-0.363 ms/step`, `+478 tok/s` at 64K), TP2 SDSA query-row sharding (`+141` to `+782 tok/s` across 4K-64K), 64 MiB MALL score slicing, dynamic MXFP4 `ReLU^2` zero-scale skipping (`-0.139 ms/step`, `+4.4%` at `c=8`), chained `kpar2` `i8a8h` decode GEMMs (`fc2`/`gdp_out` `M <= 32`, extended `M <= 8`), MTP SDSA history pruning, `c=8` `kMxMaxSlots=1024`, and seamless support for both `g=256` and uniform `all-g128` `.rad` containers. Live 2x RDNA 4 TP2 (`1M` all-VRAM, `230 W wht6`) reaches `246.7 tok/s` b=1 (`9.9-10.1 ms` p50), `686.6 tok/s` c=8 (`104.6 tok/s/req`), and `11,282` / `11,153 tok/s` 16K/64K prefill (`+3.1%` at 64K vs `r0.7.0`).
- **Fixed cross-model 3D operand handling in `libr4d_nemochonk` and GPU device-pointer crash in `nemotron35_decision_ktq` (PR #392, PR #405, Closes #357, Closes #404):** Fixed `libr4d_nemochonk` stock-op launchers (including `had_quant_act_i8g` and `gemm_nt_q`) refusing valid 3D folded operands such as `bf16[64, 24, 128]` on Qwen3.8-Flash-Next (reported by `@jintakhan`), and fixed `nemotron35_decision_ktq` dereferencing GPU device pointers during `step()`.
- **Full Round-2 repository audit, bug fixes, and CI hardening (PR #399, PR #400, PR #401):** Fixed bugs across `libr4d_nemochonk`, `deepseek41_ktq`, `gemma4_ktq`, `ricursive_ktq`, `common/ktq_arch/`, `ktqi`, and `ktquant`, removed `3,085` net lines of dead code, eliminated `ResourceWarning` file-handle leaks and PR-label races in CI, and synchronized all documentation, credits, and SPDX headers to Radiance `v2.11.0` (ABI 52).
- **Clean RDNA 4 binary audit across all 21 shipped OOT plugins:** Verified `0` errors and `0` warnings across all `3,389` packaged `gfx1201` kernels (`11,066,672/11,066,672` instructions decoded, `100.0%`), `1,606` chained kernels with `0` violations, `2,911` pure-OOT kernels with `0` spills / `0` scratch / `0` waterfalls, `51/51` host CTests, `16/16` live RDNA 4 GPU CTests, and `421` shared ops with `0` schema disagreements.

### Known Issues

- **Muse Glimmer 1.5 chat-template / multi-channel framing on stock Radiance `v2.11.0`:** Unmodified `stilldeadcode/radiance:2.11.0` lacks the upstream Muse Glimmer multi-channel chat-template fix tracked in [StillDeadcode/radiance#1433](https://codeberg.org/StillDeadcode/radiance/pulls/1433) and [StillDeadcode/radiance#1473](https://codeberg.org/StillDeadcode/radiance/issues/1473), so raw channel tags can leak into chat replies. `radiance-ktq` stays 100% pure out-of-tree against stock `stilldeadcode/radiance:2.11.0`; this will resolve automatically once upstream ships the chat-template fix in a Radiance release.

### Added
- **Muse Glimmer recipes, `ktq_recipe_check.py` layout validation, and `libr4d_museglimmer_schema_probe` (PR #391, PR #402):**
  - Added `plugins/ktquant/recipes/muse-glimmer-1.5-30b-ktq.recipe`, `muse-glimmer-1.5-30b-ktq-selective-a8-s1.recipe` (`8/364` `f16` guards, `95.8%` INT8 FLOPs), and `muse-glimmer-1.5-30b-ktq-selective-a8-s2.recipe` (`26/364` `f16` text+VLM guards, `87.1%` INT8 FLOPs), plus updated `examples/museglimmer-1.5-30b-tp{1,2}.yaml` for `v2.11.0`.
  - Added host-only `libr4d_museglimmer_schema_probe.so` so CPU-only CI runs `rad-schemas` against all 13 `libr4d_museglimmer` schemas, and expanded `tools/ktq_recipe_check.py` with Muse Glimmer layout validation.

### Performance
- **Muse Glimmer Tier-1 and Tier-2 RDNA 4 decode, verify, and prefill optimizations (PR #402):**
  - Replaced unchained stock attention across all 57 Muse Glimmer layers with chained zero-spill split-KV and `v_wmma_f32_16x16x16` (`R4D_MUSE_ATTN_WMMA`) `GQA=16` kernels fusing the output sigmoid gate (`57 -> 0` unchained layers), plus priority-75 `attn_paged` (`gqa=16`/`4w`) and `attn_paged_qrow_tree` overrides and priority-65 `gqa=8` (preserving Ling/Bailing dispatch).
  - Added precomputed `muse_rope_table` (`1,326x` fewer trig evaluations), wave-packed `muse_qk_norm_rope_kv` (`544 -> 16` blocks), 128-bit register-staged `r4d_muse_ar_sandwich.hip` (`3x -> 1x` peer reads) with ABI 52 `rad_kernel_collective() == 2` early link-gate release (`r4d_ar_link_landed`), chained persistent-WMMA `muse_logits_softcap` (`RADIANCE_MUSE_FUSE_LOGITS_CAP`), 2-lane TP prefill overlap (`RADIANCE_MUSE_PREFILL_PIPE`), opt-in lossless 16-node DFlash-2 tree verification (`RADIANCE_MUSE_DRAFT_TREE=1`), and row-sharded int8 `dflash.fc.weight` (`KTQ_DFLASH_SHARD_FC_I8=1`, `-110.5 MiB`/card at TP2).
  - Tuned narrow-N `ktqi` `ks_slices` for `attn_k`/`attn_v` and wired chained single-read multi-`suh` `ktqi_nt_prep` (`KTQ_FUSE_NT_PREP=1`) without changing `.rad` format.
- **NemoChonk-Nano Round 9 decode and prefill optimizations (PR #406):**
  - Added local `wres_write_read(1|2|out)` with nontemporal `S >= 24 MiB` streaming and TP2 exact `ar_wres_write_read_had_quant_i8g`, packed 3840-element TP2 AR + wide-residual write + 1-port read + MoE gather (`RADIANCE_NEMO_PACK_AR3840`), `n=768` `wire=6` AR, TP2 SDSA query-row sharding (`M >= 512`, `RADIANCE_NEMO_SDSA_ROW_SHARD`) with Q/O exchange, 64 MiB MALL score slicing (`RADIANCE_NEMO_SDSA_L3_MB`), dynamic MXFP4 `ReLU^2` zero-scale skipping (`RADIANCE_NEMO_MXFP4_ZSKIP`), chained paired K-parallel `i8a8h` `g=128` decode GEMMs (`RADIANCE_NEMO_I8KPAR2` `M <= 32`, `RADIANCE_NEMO_I8KPAR2_EXT` `M <= 8`), `gfx12` VGPR occupancy guard (`r4d_gfx12_occupancy.h`), MTP SDSA history pruning, `c=8` `kMxMaxSlots=1024`, and `all-g128` fused `gemm_nt_q_relu2_had_i8g` / `gemm_nt_q_quant_fp8` dispatch (100% backward-compatible with `g=256` containers).
  - Live 2x RDNA 4 TP2 BetterBench (`1M` all-VRAM, `230 W wht6`, `48/48` requests at `c=1..8`): `246.7 tok/s` combined b=1 (`9.9-10.1 ms` p50, `-0.2 ms` vs `r0.7.0`), `c=1` `235.8 tok/s` (`+5.1`), `c=4` `523.5 tok/s` (`+6.2`), `c=8` `686.6 tok/s` (`104.6 tok/s/req`), Prefill `8K` `11,205` (`+1.3%`), `16K` `11,282` (`+1.8%`), `32K` `11,307` (`+2.6%`), `64K` `11,153 tok/s` (`+3.1%`).

### Fixed
- **Cross-model 3D folded operands in `libr4d_nemochonk` stock-op launchers (PR #405, PR #406, Closes #404):**
  - Added `r4d_rows_pitch_ge()` in `common/r4d/r4d_args.h` and updated `had_quant_act_i8g`, `layernorm`, `layernorm_had_quant_i8g`, `relu2_clamped_*`, `gemm_nt_f32`, and `gemm_nt_q` (`r4d_gemm_i8a8_nemo.hip`) to accept valid 3D folded operands such as `bf16[64, 24, 128]` (fixing Qwen3.8-Flash-Next startup/step refusal reported by `@jintakhan` in Issue #404), with host (`ktq_arch_m1_test.cpp`) and GPU (`libr4d_nemochonk_gpu_test.hip`) regression tests.
- **`nemotron35_decision_ktq` GPU device-pointer dereference in `step()` (PR #392, Closes #357):**
  - Replaced direct host dereference of device logits buffers during `step()` with proper device-safe logits emission and regression coverage.
- **Round-2 plugin, core helper, `ktqi`, and `ktquant` audit fixes (PR #399, PR #401):**
  - Fixed `libr4d_nemochonk` `draft_ids_remap` `[id_bits, score_f32]` layout and standalone `enable_testing()`, `deepseek41_ktq` IQR `lw()` 7-byte `.weight` suffix + 7-operand `lin_issue` + `Ds41Vision` group offset + optional `dspark_walk`, `gemma4_ktq` assistant-head R16 span fallback, `ricursive_ktq` CAST v3 `row_gates`, and `hyv4flash`/`libr4d_qwen4moe` KFD `fgets`+`sscanf` parsers (PR #399).
  - Hardened `common/ktq_arch/` (`ktq_hpack` `pthread_once` + NaN/truncation/overflow guards, `dflash2` `op_dcap` `dlt` fix, `MoeQKTQ::shared_up` multi-pass `w.aq_in` guard, `r4d_args`/`ktqi_abi` guards), `ktqi` 2 GiB `down_gather` overflow guard, `ktquant` unknown `hpack` option refusal + `ratio <= 1.0` clamp + `ENOENT` stamp reset, and cached CMake git-rev forks (`84 -> 4`, PR #401).

### Changed
- **Repository cleanup, CI/tool hardening, and ABI 52 documentation sync (PR #399, PR #400):**
  - Removed `3,085` net lines of dead code across plugins and aligned SPDX headers (`@C_Tamas` provenance on 5 `libr4d_nemochonk` files) and STE01 wording (PR #399).
  - Hardened `.forgejo/workflows/pr-labels.yml` (`--live-fallback` race fix), `tools/gpu_gate_oot.sh` (7-binary spill parity), `tools/lint_repo.py` (fixed 5 `ResourceWarning` file-handle leaks), `tools/auto_release_gate.sh`, `tools/decision_proxy.py`, and `tools/radisa_audit_oot.py`, and updated `docs/FEATURE_PARITY.md`, `docs/ENVIRONMENT.md`, `plugins/ktquant/recipes/README.md`, `NOTICE`, `CONTRIBUTORS.md`, `README.md`, `AGENTS.md`, `llms.txt`, `SECURITY.md`, and `model-catalog.json` (PR #400).
  - Aligned `libr4d_museglimmer_gpu_test` AR host reference (`ref_sumsq_vec8`) to match the `VEC8` 128-bit sum-of-squares reduction order introduced in PR #402 (`ulp=(0,0)` / `(0,1)` across P2P and host-mailbox twins).

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.11.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `346/346` targets built cleanly, `51/51` host unit and ABI 52 claim tests PASS (`99/99` Python tool tests with `-W error::ResourceWarning`), `16/16` live RDNA 4 GPU CTests PASS (`ktqi` 9/9 including `ktqi_ks` and `ktqi_aq`, `libr4d_museglimmer_gpu_test` all 29 kernels, `libr4d_nemochonk_gpu_test` including Issue #404 3D operands and Round 9 kernels, plus `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`, and `libr4d_qwen4_prefill`), `21/21` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.11.0` `rad-info --plugins` (`21` OOT plugins loaded, stock retained) and `rad-schemas` (`421` shared ops, `0` disagree across all `8` OOT kernel libraries and all stock `v2.11.0` kernel libraries), `chain_scalar_audit_oot.py --check` `1,606` chained kernels (`1,541` keep `s_dcache_inv`, `65` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,911` kernels across all `7` pure-OOT packaged kernel plugins (`ktqi.so` `2,028`, `libr4d_qwen4moe.so` `410`, `libr4d_nemochonk.so` `289`, `libr4d_museglimmer.so` `132`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`286` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py` (`20` examples, `3` workflows, `26` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.11.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree including `libr4d_nemochonk_schema_probe.so` and `libr4d_museglimmer_schema_probe.so`), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`) across all `8` packaged `gfx1201` kernel libraries:** `53` unique ELF objects, `3,389` kernels + `106` functions (`11,066,672/11,066,672` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (including `--strict` PASS across all `7` pure-OOT libraries: `46` objects, `3,103` kernels, `92` functions, `10,179,854/10,179,854` instructions, `0` errors, `0` warnings).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.11.0`):** verified on `radiance-ktq-ktq-2.11.0-r0.7.1-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `21` OOT plugins active, stock retained, `0` schema disagreements, `plugin-manifest.json` validated).

### Contributors
- [@jintakhan](https://codeberg.org/jintakhan): Reported the 3D operand shape refusal (`bf16[64, 24, 128]`) in `libr4d_nemochonk` `had_quant_act_i8g` on Qwen3.8-Flash-Next (Issue #404), fixed across all stock-op launchers in PR #405 and PR #406.
- [@C_Tamas](https://codeberg.org/C_Tamas): Aligned SPDX provenance across `libr4d_nemochonk` files (`r4d_rows.cpp`, `r4d_shapes.cpp`, `r4d_plugin.h`, `CMakeLists.txt`, `libr4d_nemochonk_claim_test.cpp`) for upstream PR #1455/#1456 ports in PR #399.
- [@keptn42](https://codeberg.org/keptn42): Delivered the Muse Glimmer Tier-1 and Tier-2 RDNA 4 kernel and recipe wave (PR #391, PR #402), NemoChonk-Nano Round 9 decode and prefill optimizations (PR #406), the cross-model 3D operand fix for Issue #404 (PR #405) and `nemotron35_decision_ktq` device-pointer fix (PR #392), the Round-2 plugin, core, CI, and documentation audit (PR #399, PR #400, PR #401), and verified and packaged `ktq-2.11.0-r0.7.1`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.11.0-r0.7.0...ktq-2.11.0-r0.7.1

## ktq-2.11.0-r0.7.0 (2026-12-19)

> **Upgrade for `stilldeadcode/radiance:2.11.0` (Plugin ABI 52):** Targets unmodified `stilldeadcode/radiance:2.11.0` (Plugin ABI bumped from 51 to 52). Upgrade Radiance to `v2.11.0`, replace your plugin folder or tarball, and restart. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged with no model re-conversion required.

### Highlights

- **Full Radiance `v2.11.0` (ABI 52) support and first-class NemoChonk-Nano (`nemochonk_ktq.so` + `libr4d_nemochonk.so`, 20th and 21st shipped OOT plugins):** Rebuilt the entire plugin suite against stock `stilldeadcode/radiance:2.11.0`, enabled NemoChonk-Nano by default, and shipped ready-to-use 1M all-VRAM TP2 serving configs. Live TP2 NemoChonk-Nano serving on 2x RDNA 4 (`1M` all-VRAM) reaches `246-247 tok/s` single-stream decode (`c=8` `684-713 tok/s`) and `10.1-11.7k tok/s` 64K prefill (`+41%` to `+65%` faster prefill vs Round 6).
- **Fixed non-P2P multi-GPU startup on NemoChonk and Muse Glimmer:** Added host-mailbox fallback kernels for every TP2 collective op in `libr4d_nemochonk` and `libr4d_museglimmer`, resolving the `enable_peer: invalid device ordinal` startup error on non-P2P 2-GPU systems and `--p2p off` runs.
- **Faster `ktqi` MoE prefill and Qwen 4 MTP accuracy alignment:** Replaced per-dispatch device generation bumps with a mapped pinned host seqlock and added a zero-spill `BM=128` down tile path in `ktqi.so` (`-6.7%` to `-7.7%` MoE prefill kernel time on Qwen 4 and NemoChonk), and ported stock `v2.11.0`'s flat GemmaRMSNorm (`ngroup=1`) MTP fix and `mtp-draft-head-q2` option into `qwen4_ktq`.
- **Cleaner repository structure and Tier 1-4 model tiers:** Archived experimental `PP2xTP2` to branch `exp/pp2xtp2`, moved benchmark runners into `keptn42/ktq-tooling`, deduplicated shared RDNA 4 helper headers into `common/r4d/`, and standardized documentation on clear Tier 1-4 model support tiers.
- **Clean RDNA 4 binary audit across all 21 shipped OOT plugins:** Verified `0` errors and `0` warnings across all `3,223` packaged `gfx1201` kernels (`10,563,601/10,563,601` instructions decoded, `100.0%`), `1,521` chained kernels with `0` violations, `2,731` pure-OOT kernels with `0` spills / `0` scratch / `0` waterfalls, `50/50` host CTests, and `21/21` ELF `.comment` binary attribution checks.

### Added
- **Radiance `v2.11.0` (Plugin ABI 52) port and default-enabled NemoChonk-Nano (`nemochonk_ktq.so`, `libr4d_nemochonk.so`, PR #387, Ref #376, Ref #386):**
  - Bumped `radiance-target.json`, `CMakeLists.txt`, `cmake/KtqOotHelpers.cmake`, `Dockerfile.*`, `install.sh`, `tools/`, and `.forgejo/workflows/ci.yml` from `v2.10.1` (ABI 51) to `v2.11.0` (ABI 52).
  - Flipped `KTQ_BUILD_NEMOCHONK=ON` by default against the stock `v2.11.0` SDK, wired `nemochonk_ktq.so` and `libr4d_nemochonk.so` into `package_release.sh`, `smoke_docker_oot.sh`, `verify_oot.sh`, `gpu_gate_oot.sh`, `upstream_watch.py`, and CI isolated builds, and added host-only `libr4d_nemochonk_schema_probe.so` for CPU CI `rad-schemas` checks.
  - Aligned `relu2_clamped_had_quant_i8g`, `relu2_clamped_quant_fp8` (1-element `active_rows` slice), and `ar_wres_write` (local bf16 `u + u2` before 2-rank exact AR) to verbatim stock `v2.11.0` schemas and semantics, and namespaced the 3 unfused OOT subset ops (`nemo_mqa_attn_sparse`, `nemo_gdp_update_rsplit`, `nemo_router_sigmoid_gemm_topk_scatter`) so stock `mistrallarge5` runs unaffected alongside `libr4d_nemochonk.so`.
  - Ported upstream `v2.11.0` fixes into `qwen4_ktq` (`mtp_enter` flat GemmaRMSNorm `ngroup=1` and `mtp-draft-head-q2` `auto|on|off` plugin option) and `deepseek41_ktq` (`ds41_vision.h` merged-rows capacity check).

### Performance
- **NemoChonk Round 5, Round 6, and Round 7 `v2.11.0` decode and prefill fusions (PR #374, PR #385, PR #388):**
  - Added Round 5 width-split MoE, block-39 fusion, `ar_wres_write_readout_rmsnorm`, `mtp_ar_enorm_hnorm_had_quant_i8g`, `mtp_ar_x0_rmsnorm_had_quant_i8g`, and `ktqi` fused decode `rotate128+a8q` into `moe_ktq_up` (PR #374).
  - Added Round 6 `verify_had_rows`, `dsp8_merge`, and `proposal_wave` ports (upstream PR #1455/#1456 by `@C_Tamas`), `sdsa_dense_prep`, DPP16 decode butterflies, and single-pass `rmsnorm_had_quant_i8g` (PR #385).
  - Wired stock `v2.11.0` fused `moe_gemm_q_relu2_fp8`, 22-operand fused `gdp_update`, and fused `mqa_attn_sparse` (`o_q`/`o_scale`) into `nemochonk_ktq` / `MoeQKTQ`, cut prefill wide-residual BF16 all-reduces in half via local `add(u, u2) -> u`, raised `moe_pass_cap` to `4096`, and refreshed `examples/nemochonk-nano-tp2-{1m,fast,640k}.yaml` (PR #388).
  - Live unified BetterBench on 2x RDNA 4 (`stilldeadcode/radiance:2.11.0`, full `1M` all-VRAM): `230 W exact` `246.2 t/s` b=1 / `684.3 t/s` c=8 / `10,294` PP 16K / `10,091 t/s` PP 64K; `230 W wht6` `246.0 t/s` b=1 / `689.1 t/s` c=8 / `11,081` PP 16K / `10,822 t/s` PP 64K; `300 W wht6` `246.8 t/s` b=1 / `713.1 t/s` c=8 / `11,974` PP 16K / `11,746 t/s` PP 64K.
- **`ktqi` MoE prefill optimizations (PR #390):**
  - Replaced per-dispatch device generation bumps with a mapped pinned host seqlock in `plugins/ktqi/{moe.c,ktqi_moe_dev.h,ktqi_slot_table.h}`, switched to a `t`-outer / `j`-inner `ds_load_b64` remap with batched fixed-point `ACC_OUT` updates and bit-exact `OPW=1` paired sums, and added a zero-spill `BM=128` `down`/`dng` path (`K >= 1024 && T >= 64 * E`), cutting `M=4096` `H_A8=1` kernel time by `-6.7%` on Qwen 4 TP1 and `-7.7%` on NemoChonk `down`.

### Fixed
- **Non-P2P host-mailbox TP2 AR twins in `libr4d_nemochonk` and `libr4d_museglimmer` (PR #389):**
  - Gated all 15 collective AR ops in `libr4d_nemochonk` and both collective AR ops in `libr4d_museglimmer` on `RAD_FACT_P2P == 1` and added matching `RAD_FACT_P2P == 0` `_host` twins with dedicated `*_host_init` entry points so non-P2P 2-GPU systems and `--p2p off` never call `hipDeviceEnablePeerAccess` (reported by `GlowsourceAI` on Hugging Face).
  - Fixed 3 host-mailbox synchronization bugs in `libr4d_museglimmer/r4d_muse_ar_sandwich.hip` (missing block fence/barrier after `my_stage` writes, missing `!stage` guard on `r4d_ar_link_wake`, and P2P vs host instance map key collision), set `rad_kernel_concurrent(i) = 0` for collectives in `libr4d_nemochonk`, and added claim + 2-card GPU host-twin tests.
- **Narrow-N `ktqi` MoE K-split scratch alignment (PR #374):**
  - Aligned narrow-N MoE K-split scratch sizing with launch dispatch in `plugins/ktqi/moe.c`.

### Changed
- **Repository de-bloat and Tier 1-4 standardization (PR #377, PR #382, PR #383, PR #384, Closes #378, Closes #379, Closes #380):**
  - Demoted `ricursive_ktq` / Ripple-65B to Tier 4 WIP (PR #377), removed migrated benchmark runners (`keptn42/ktq-tooling`) and stale GPU scripts, and standardized docs on Tier 1-4 model tiers (PR #382).
  - Deduplicated 7 byte-identical `r4d_*.h` helper headers into `common/r4d/` across `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, and `libr4d_nemochonk` (PR #383).
  - Archived experimental `PP2xTP2` to branch `exp/pp2xtp2` and removed it from `main` (PR #384).

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.11.0` SDK (Plugin ABI 52, `gfx1201`):**
  - `337/337` targets built cleanly, `50/50` host unit and ABI 52 claim tests PASS (`95/95` Python tool tests), `21/21` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.11.0` `rad-info --plugins` (`21` OOT plugins loaded, stock retained) and `rad-schemas` (`0` disagree across all `8` OOT kernel libraries and all stock `v2.11.0` kernel libraries), `chain_scalar_audit_oot.py --check` `1,521` chained kernels (`1,468` keep `s_dcache_inv`, `53` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,731` kernels across all `7` pure-OOT packaged kernel plugins (`ktqi.so` `2,016`, `libr4d_qwen4moe.so` `410`, `libr4d_nemochonk.so` `225`, `libr4d_museglimmer.so` `28`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.11.0` ABI 52):** Full host build, CTest suite, `rad-schemas` probe (`0` disagree including `libr4d_nemochonk_schema_probe.so`), isolated per-plugin matrix (`16` plugins), and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`) across all `8` packaged `gfx1201` kernel libraries:** `50` unique ELF objects, `3,223` kernels + `100` functions (`10,563,601/10,563,601` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (including `--strict` PASS across all `7` pure-OOT libraries: `43` objects, `2,923` kernels, `9,670,738/9,670,738` instructions, `0` errors, `0` warnings).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.11.0`):** verified on `radiance-ktq-ktq-2.11.0-r0.7.0-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `21` OOT plugins active, stock retained, `0` schema disagreements, `plugin-manifest.json` validated).

### Contributors
- [@C_Tamas](https://codeberg.org/C_Tamas): Authored the `verify_had_rows`, `dsp8_merge`, and `proposal_wave` RDNA 4 kernels (upstream `StillDeadcode/radiance` PR #1455 and #1456) ported into `libr4d_nemochonk` in PR #385.
- [GlowsourceAI](https://huggingface.co/GlowsourceAI): Reported the TP2 non-P2P startup failure (`enable_peer: invalid device ordinal`) on Hugging Face, leading to the host-mailbox `_host` AR twin fix across `libr4d_nemochonk` and `libr4d_museglimmer` in PR #389.
- [@keptn42](https://codeberg.org/keptn42): Ported `radiance-ktq` to Radiance `v2.11.0` (Plugin ABI 52) and enabled NemoChonk-Nano by default (PR #387), delivered NemoChonk Round 5/6/7 decode and prefill fusions and updated 1M TP2 configs (PR #374, PR #385, PR #388), fixed non-P2P TP2 host-mailbox AR twins across `libr4d_nemochonk` and `libr4d_museglimmer` (PR #389), optimized `ktqi` MoE prefill with mapped host seqlock and zero-spill `BM=128` down (PR #390), completed the `r0.7.0` repo de-bloat and Tier 1-4 standardization (PR #377, PR #382, PR #383, PR #384), and verified and packaged `ktq-2.11.0-r0.7.0`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.10.1-r0.6.16...ktq-2.11.0-r0.7.0

## ktq-2.10.1-r0.6.16 (2026-12-19)

> **Drop-in upgrade for `stilldeadcode/radiance:2.10.1` (Plugin ABI 51):** Targets unmodified `stilldeadcode/radiance:2.10.1` (Plugin ABI 51 unchanged from `r0.6.15`). Replace your plugin folder or tarball and restart. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Meta Muse Glimmer 1.0 and 1.5 30B dense KTQ-v1 support (`museglimmer_ktq.so` + `libr4d_museglimmer.so`, 18th and 19th shipped OOT plugins):** Added full dense KTQ-v1 serving for Muse Glimmer 1.0 and 1.5 with 1M context, hybrid 3:1 sliding-window and full attention (YaRN), attention output sigmoid gate, dual-epsilon sandwich RMSNorm, BF16 Pixtral vision (plus v2.11+ compressed video readiness), official DFlash-2 speculation (`3.1x` to `3.3x` decode speedup), and 6 auto-loaded zero-spill RDNA 4 fusion kernels (zero stock overrides). Verified on RDNA 4 (`230 W`) at `104.3 tok/s` TP1 and `124.1 tok/s` TP2 BetterBench decode with exact 6-decimal KLD parity (`0.043006`).
- **Per-file SPDX copyright headers, hardened `NOTICE`, and ELF `.comment` binary provenance:** Audited every tracked source file and Dockerfile file by file with SPDX license and copyright headers enforced in CI, updated `install.sh` to copy `LICENSE`, `NOTICE`, `CONTRIBUTORS.md`, and `LICENSES/` alongside built plugins, and embedded zero-runtime-overhead `radiance-ktq:<target>` attribution records into the ELF `.comment` section of every shipped `.so` binary (`readelf -p .comment`).
- **Clean RDNA 4 binary audit across all 19 shipped OOT plugins:** Verified `0` errors across all `2,974` packaged `gfx1201` kernels (`10,008,853/10,008,853` instructions decoded, `100.0%`), `1,411` chained kernels with `0` violations, `48/48` host CTests, `109/109` Python tool tests, and `19/19` ELF `.comment` binary attribution checks.

### Added
- **Meta Muse Glimmer 1.0 and 1.5 dense KTQ plugin and RDNA 4 delta kernels (`museglimmer_ktq.so`, `libr4d_museglimmer.so`, PR #372, Closes #371):**
  - Mapped `self_attn.gate_proj` to `attn_gate` in `plugins/ktquant/ktq_quant.cpp` for Muse Glimmer `.rad` conversion.
  - Added optional `post_eps` (`RAD_P_F64`) to `ktqi_actq` sandwich norm (`post=1`) in `plugins/ktqi/` so Muse Glimmer uses `post_eps=1e-8` alongside `eps=1e-5` without altering Gemma 4 callers, verified bit-exact (`434/434` GPU checks in `ktqi/test_aq`).
  - Added `plugins/libr4d_museglimmer/` exporting 6 chained zero-spill `gfx1201` kernels (`muse_qk_norm_rope_kv`, `muse_sigmoid_mul`, `muse_post_norm_add`, `muse_sandwich_norm`, `muse_ar_post_norm_add`, `muse_ar_sandwich_norm`) covering single-token decode, DFlash-2 verify (`T=2..16`), and TP2 collectives (P2P + host mailbox, exact BF16 + WHT6 wire) with zero stock op overrides, plus host claim and GPU unit test suites.
  - Added `plugins/museglimmer_ktq/` claiming `("museglimmer", "ktq")` and `("museglimmer", "exl3")` with `RAD_CHAIN_ALWAYS`, hybrid vocab edges, BF16 Pixtral vision with `video_compression_ratio=4` support gated on `batch->enc == RAD_MM_VIDEO` (compatible with both stock `v2.10.1` images and `v2.11+` compressed video), official DFlash-2 + DFlash-1 drafters, and ready-to-use `examples/museglimmer-1.5-30b-tp1.yaml` and `examples/museglimmer-1.5-30b-tp2.yaml` configs.
- **Per-file SPDX copyright audit, hardened `NOTICE`, and ELF `.comment` binary attribution (PR #368, PR #369):**
  - Standardized `SPDX-License-Identifier` and per-author `SPDX-FileCopyrightText` headers across all tracked code, CMake, script, and Docker files, updated `NOTICE` for Apache-2.0 Section 4(d) and third-party MIT attribution (`exllamav3`, `ggml`), and enforced SPDX validation in `tools/lint_repo.py` and `tools/tests/test_lint_and_audits.py`.
  - Added `cmake/ktq_binary_ident.cpp.in` and `ktq_add_binary_ident()` in `cmake/KtqOotHelpers.cmake` (with `.git` presence guard, `CMAKE_CONFIGURE_DEPENDS` tracking, token sanitization, and per-target `BINARY_DIR` output) wired into all OOT plugin targets, verified automatically by CI (`Verify ELF .comment binary attribution`) and `tools/tests/test_oot_plugin_lists.py`.
  - Updated `install.sh` to install `LICENSE`, `NOTICE`, `CONTRIBUTORS.md`, and `LICENSES/` into `RADIANCE_HOME`, and forwarded optional `KTQ_GIT_REV` through `install.sh` and `Dockerfile.build`.

### Performance
- **Opt-in future-ABI NemoChonk Round 3 and Round 4 RDNA 4 kernels (PR #370, `-DKTQ_BUILD_NEMOCHONK=ON`):**
  - Added chained RDNA 4 decode and MTP kernels in `plugins/libr4d_nemochonk/` (`r4d_moe_mxfp4_decode.hip`, `r4d_mtp_fused.hip`, `r4d_ple_conv_w4_bf16.hip`, `r4d_sdsa_fused.hip`, `r4d_layernorm_bf16.hip`, `r4d_draft_ids_remap.hip`, fused TP2 `ar_wres_write_read`, 128-WG `v_dot2_f32_bf16` router, 192-WG `gdp_update_rsplit`) and narrow-down `K>=2560` split-K support in `plugins/ktqi/moe.c`, lifting preview TP2 NemoChonk decode to `235.3 tok/s` (`c=8 621.2 tok/s`) at `230 W`. Remains opt-in (`OFF` by default) on stock Radiance `v2.10.1` ahead of `v2.11.0`.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.10.1` SDK (Plugin ABI 51, `gfx1201`):**
  - `304/304` targets built cleanly, `48/48` host unit and ABI 51 claim tests PASS (`109/109` Python tool tests), `19/19` packaged OOT plugins verified via `readelf -p .comment`, stock `stilldeadcode/radiance:2.10.1` `rad-info --plugins` (`19` OOT plugins loaded, stock retained) and `rad-schemas` (`0` disagree), `chain_scalar_audit_oot.py --check` `1,411` chained kernels (`1,363` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,482` kernels across all `6` pure OOT packaged kernel plugins (`ktqi.so` `1,992`, `libr4d_qwen4moe.so` `410`, `libr4d_museglimmer.so` `28`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py` (`26` examples, `3` workflows, `23` recipes), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang and GCC host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.10.1` ABI 51):** Full host build, CTest suite, isolated per-plugin matrix, and automated ELF `.comment` check PASS on Codeberg CI.
- **RDNA 4 binary ISA audit (`tools/radisa_audit_oot.py`) across all `7` packaged `gfx1201` kernel libraries:** `35` unique ELF objects, `2,974` kernels + `70` functions (`10,008,853/10,008,853` instructions decoded, `100.0%`), **`0` errors, `0` incomplete** (`0` warnings under `--strict` across all `6` pure OOT libraries `ktqi.so`, `libr4d_museglimmer.so`, `libr4d_qwen4moe.so`, `libr4d_qwen4_prefill.so`, `libr4d_bailing.so`, and `libr4d_ricursive.so`; `8` pre-existing `0 VGPR / 2 SGPR (0 B/lane)` review advisories in `libr4d_hy4flash.so`).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.10.1`):** verified on `radiance-ktq-ktq-2.10.1-r0.6.16-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `19` OOT plugins active, stock retained, `0` schema disagreements, `plugin-manifest.json` validated).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Added Meta Muse Glimmer 1.0 and 1.5 dense KTQ support (`museglimmer_ktq`, `libr4d_museglimmer`, `ktqquant` `attn_gate`, `ktqi` `post_eps`, TP1/TP2 configs, Issue #371 / PR #372), completed the per-file SPDX copyright audit, `NOTICE` hardening, `lint_repo.py` enforcement, and CMake ELF `.comment` binary attribution (PR #368, PR #369), merged opt-in NemoChonk Round 3 and Round 4 RDNA 4 kernels (PR #370), and verified and packaged `ktq-2.10.1-r0.6.16`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.10.1-r0.6.15...ktq-2.10.1-r0.6.16

## ktq-2.10.1-r0.6.15 (2026-12-18)

> **Drop-in upgrade for `stilldeadcode/radiance:2.10.1` (Plugin ABI 51):** Targets unmodified `stilldeadcode/radiance:2.10.1` (Plugin ABI 51 unchanged from `r0.6.14`). Replace your plugin folder or tarball and restart. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Faster Qwen 4 and MoE prefill on existing and shared-`suh` models:** Added a zero-format-break layer-shared `suh` MoE INT8 prefill fast path (`KTQI_MOE_SHARED_SUH=1`, 6 waves/EU, CBG=2 `up`/SSUH tiling) and single-pass 16K MoE row sizing with TP2 zero-atomic `moe_ktq_down` + `ar_gather_hc_write` in `qwen4_ktq`, lifting end-to-end TP2 Qwen 4 prefill by `+7.4%` to `+9.4%` on existing `.rad` models (`64K: 12.69k -> 13.88k tok/s`) and up to `+19.2%` to `+22.1%` (`16K: 15.78k`, `64K: 15.44k tok/s`) with shared-`suh` containers.
- **New `nemotron35_decision_ktq` plugin and `/v1/systemone` proxy (17th shipped OOT plugin):** Added full KTQ support for `Nemotron-3.5-Decision-8B` (`ministral3`, TP1 bidirectional single-pass logits, zero KV cache) over a shared Ministral-3 backbone, paired with the engine-neutral `tools/decision_proxy.py` matching NVIDIA's `<SPECIAL_101>` prompt and criteria format.
- **Mainline Tier 4 WIP NemoChonk-Nano (`nemochonk_ktq` + `libr4d_nemochonk`):** Integrated hybrid KTQ-v1 + native MXFP4 routed experts, latent MoE dimensions in `ktqi`, coupled serial MTP with 2-bit `DraftHeadQ2`, and 8 chained RDNA 4 kernel units (`65` kernels, `0` spills) into `main` behind opt-in `-DKTQ_BUILD_NEMOCHONK=ON` ahead of Radiance `v2.11.0`, verified on 2x R9700 TP2 at `200.1 tok/s` BetterBench decode (`+30.8%`) and `8,628 tok/s` 8K prefill (`+26.7%`).
- **Rotated-only FP32 HyperConn tile store fix and DeepSeek-V4.1 TP8 / MXFP4 upgrade:** Fixed the missing LDS tile store for rotated-only INT8 outputs in `libr4d_qwen4moe` `hc_read_f32` (Issue #362 / PR #363 by `@Sergey7210`), and added per-layer trunk MXFP4 plus `f32` TP8 indexer `all_gather` in `deepseek41_ktq`.
- **Clean RDNA 4 binary audit across all `gfx1201` kernel libraries:** Verified `0` errors and `0` warnings across all `3,011` audited `gfx1201` kernels (`10,114,194/10,114,194` instructions decoded, `100.0%`), `398` shared ops with `0` schema disagreements, `45/45` host CTests, and `107/107` Python tool tests.

### Added
- **Nemotron-3.5-Decision-8B plugin (`nemotron35_decision_ktq.so`) and `/v1/systemone` proxy (PR #358, PR #359, Ref #357):**
  - Extracted the shared 34-layer bidirectional Ministral-3 KTQ backbone into `common/ktq_arch/rad_block_ministral3_ktq.h` (YaRN, `llama_4_scaling_beta`, exact BF16 RMSNorm rounding, `causal=0` `embed_attn`, KTQ + per-tensor `i8a8h` + `KtqAq` prefill) reused by both `nemotron35_embed_ktq` and `nemotron35_decision_ktq`.
  - Added `plugins/nemotron35_decision_ktq/` claiming `("ministral3", "ktq")` and `("ministral3", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, zero-KV `rad_declare_logits`, host unit and ABI 51 claim tests, `plugins/ktquant/recipes/nemotron-3.5-decision-8b-ktq.recipe`, and `examples/nemotron35-decision-8b-tp1.yaml`.
  - Added `tools/decision_proxy.py` and `tools/tests/test_decision_proxy.py` serving `/v1/systemone` and `/v1/decisions` (`choice`, `noul`, `score`) with NVIDIA `<SPECIAL_101>` JSON prompt rendering, reserved-token sanitization, and `decision.json` token ID loading.
- **Mainline Tier 4 WIP NemoChonk-Nano support (`nemochonk_ktq` + `libr4d_nemochonk`, PR #365, PR #366):**
  - Extended `ktqi` and `ktqquant` to support latent MoE hidden and intermediate dimensions (`1024 -> 512 -> 1024`) across `ktqi_moe_bank.h`, `rad_block_moe_q_ktq.h`, `ktqi_moe_abi.h`, `moe.c`, `moe_ref.c`, `ktqr4d_common.hip.h`, and host tests.
  - Added `plugins/nemochonk_ktq/` (`-DKTQ_BUILD_NEMOCHONK=ON` opt-in on `v2.10.1`) with hybrid per-layer KTQ-v1 + native MXFP4 routed experts, `IQ8R` trunk and LM head, FP8 sparse-MQA KV cache (`kv_fp8_ok=1`), coupled serial MTP with 2-bit `DraftHeadQ2` and `logit_rerank_i8`, fused MTP post-layer `add_rmsnorm`, and TP2/TP4 serving examples (`examples/nemochonk-nano-tp2-{640k,1m}.yaml`, `examples/nemochonk-nano-tp4-1m.yaml`).
  - Added `plugins/libr4d_nemochonk/` (`8` chained `gfx1201` HIP kernel units, `10` ABI 51 schemas, `65` kernels, `0` spills / `0` scratch / `0` waterfalls): F32 Ozaki/BF16 WMMA GEMM, paired-row sparse MQA `h256`, fused GDP post-norm and row-split decode update, clamped ReLU^2 quantizers, fused wide-residual reads and TP2 all-reduce writeback, and fused sigmoid router top-k scatter, plus host claim and GPU test suites.
- **DeepSeek-V4.1 per-layer trunk MXFP4 and TP8 `f32` `all_gather` (PR #356):**
  - Enabled per-layer native OCP MXFP4 routed expert probing alongside KTQ trellis layers on trunk layers `blk.0..39` in `plugins/deepseek41_ktq/deepseek41_ktq.cpp`.
  - Switched CSA2 indexer `all_gather` ops from `i32` to `f32` for stock `libr4d` `world=8` TP8 compatibility, added bare-key fallback in `gs()` and `RADIANCE_CALIB_DIR`/`LAYER_LO`/`LAYER_HI` env fallbacks, and added host unit test coverage.

### Performance
- **Zero-format-break layer-shared `suh` MoE INT8 prefill and Qwen 4 TP2 prefill fast paths (PR #361, PR #365, PR #366):**
  - Added automatic per-layer device detection of identical `suh == suh1` across routed experts in `plugins/ktqi/` (cached in `KtqiSlotTable`, zero host sync, `KTQI_MOE_SHARED_SUH=0|1`, `moe-shared-suh=auto|on|off`), quantizing activations once per token into a `16x` smaller L2-resident buffer with double-buffered `BUFS=2` loads at 6 waves/EU (`0` VGPR spills).
  - Unlocked 6 waves/EU for shared-`suh` `NW>2` (`K5.375..K7.875`) by dropping `svh_early`, skipped the trailing LDS barrier on the last `m`-tile, and extended `CBG=2` MoE I8 prefill tiling to single-matrix `up` and SSUH paths with fixed `MATS != 2` epilogue wave stride.
  - Sized `max_rsrc_rows` in `plugins/qwen4_ktq/qwen4_ktq.cpp` from `KTQI_A8_ROW_BYTES` so 16K prefill runs in one MoE pass per layer, and preferred zero-atomic `moe_ktq_down` + fused TP2 `ar_gather_hc_write` across 2K..64K.

### Fixed
- **Rotated-only INT8 HyperConn tile store in `libr4d_qwen4moe` (PR #363, Closes #362):**
  - Updated `hc_read_f32` in `plugins/libr4d_qwen4moe/r4d_hc_f32.hip` to guard the LDS tile store with `if (q || rq)` matching the scalar path, fixing corrupted logits on rotated-only INT8 HyperConn outputs (`f32-residual=on`), and added a GPU regression test in `plugins/libr4d_qwen4moe/tests/libr4d_qwen4moe_gpu_test.hip`.
- **NemoChonk MTP layer 72 prefix fix (PR #366):**
  - Fixed double-prefix `mtp.blk.72` weight declarations in `plugins/nemochonk_ktq/rad_block_ml5_mtp.h` so layer 72 quantizes to `iq8r` cleanly, and upgraded `eh_proj` to `LinearQ`.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.10.1` SDK (Plugin ABI 51, `gfx1201`):**
  - `268/268` targets, `45/45` host unit and ABI 51 claim tests (`107/107` Python tool tests), stock `stilldeadcode/radiance:2.10.1` `rad-info --plugins` (`17` OOT plugins loaded, stock retained) and `rad-schemas` (`398` shared / `0` disagree), `chain_scalar_audit_oot.py` `1,397` chained kernels across the `6` packaged HIP libraries plus `30` chained kernels in standalone `libr4d_nemochonk.so` (`0` violations), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,454` kernels across all `5` pure OOT packaged kernel plugins (`ktqi.so` `1,992`, `libr4d_qwen4moe.so` `410`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_nemochonk.so` (`65` kernels, `0` spills, `0` private scratch, `0` waterfalls) and `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch), `libr4d_nemochonk_claim_test` PASS (`10` schemas, `16` kernels, ABI 51), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang host CI (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.10.1` ABI 51):** Full host build and CTest suite PASS on Codeberg CI.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `7` `gfx1201` kernel libraries (all `6` packaged libraries plus opt-in `libr4d_nemochonk.so`):** `40` unique ELF objects, `3,011` kernels + `80` functions (`10,114,194/10,114,194` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`7/7` PASS).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.10.1`):** verified on `radiance-ktq-ktq-2.10.1-r0.6.15-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `17` OOT plugins active, stock retained, `398` shared ops / `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Sergey7210](https://codeberg.org/Sergey7210): Reported and fixed the missing LDS tile store for rotated-only INT8 outputs in `libr4d_qwen4moe` `hc_read_f32` (`if (q || rq)`) with a GPU regression test and 35-token reproducer (Issue #362, PR #363).
- [@keptn42](https://codeberg.org/keptn42): Added the zero-format-break layer-shared `suh` MoE INT8 prefill fast path, CBG=2 `up`/SSUH tiling, and Qwen 4 TP2 single-pass prefill + `ar_gather_hc_write` routing (PR #361, PR #365, PR #366), added `nemotron35_decision_ktq` and `tools/decision_proxy.py` (PR #358, PR #359), integrated mainline Tier 4 WIP `nemochonk_ktq` and `libr4d_nemochonk` (PR #365, PR #366), added DeepSeek-V4.1 per-layer trunk MXFP4 and TP8 `f32` `all_gather` (PR #356), and verified and packaged `ktq-2.10.1-r0.6.15`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.10.1-r0.6.14...ktq-2.10.1-r0.6.15

## ktq-2.10.1-r0.6.14 (2026-12-16)

> **Drop-in upgrade for `stilldeadcode/radiance:2.10.1` (Plugin ABI 51):** Targets unmodified `stilldeadcode/radiance:2.10.1` (Plugin ABI 51 unchanged from `v2.10.0`). Replace your plugin folder or tarball and upgrade Radiance to `v2.10.1`. Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Full Radiance `v2.10.1` support with fused rotated-INT8 gated GEMM folds:** Rebuilt all 16 out-of-tree plugins against stock `stilldeadcode/radiance:2.10.1` (ABI 51) and wired the new `v2.10.1` `moe_gemm_q_gated` and `gemm_nt_q_gated` (`i8a8h`, `M <= 64`) fusions into `MoeQKTQ` (routed and shared experts) and `Dflash2Ktq`, cutting launch overhead on Qwen 4 hybrid `i8a8h` shared experts, rotated-INT8 MTP drafters, and rotated-INT8 DFlash2 drafters.
- **Per-tensor stock rotated INT8 (`i8a8h`) across all KTQ architectures:** Extended mixed `i8a8h` + `ktqi` linear support beyond `qwen35_ktq` to `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `hyv4flash`, and `ricursive_ktq`, so sensitive linear groups can stay at near-lossless stock rotated INT8 alongside `ktqi` weights in the same `.rad` container.
- **Opt-in FP32 HyperConn residual stream for Qwen 4 (`f32-residual`):** Added chained RDNA 4 FP32 HyperConn residual kernels in `libr4d_qwen4moe.so` (`0` spills) and the `f32-residual` plugin option (`auto` / `on` / `off`) in `qwen4_ktq` to reduce BF16 accumulation drift across deep residual stacks.
- **Updated Qwen 4 serving profiles and fast TP2 config:** Refreshed the Qwen 4 35B-A3B TP1/TP2 example YAMLs and added a ready-to-run `examples/qwen4-35b-a3b-tp2-fast.yaml` max-speed configuration.
- **Clean RDNA 4 binary audit across all 16 OOT plugins:** Verified `0` errors and `0` warnings across all `2,850` shipped `gfx1201` kernels (`100.0%` decoded), `398` shared ops with `0` schema disagreements, and `43/43` host tests.

### Added
- **Radiance `v2.10.1` target bump and fused `i8a8h` gated GEMM folds (PR #354):**
  - Bumped `radiance-target.json`, CMake defaults, Dockerfiles, CI workflows, installer, and release/smoke tooling from `v2.10.0` to `v2.10.1` (Plugin ABI 51 unchanged).
  - Wired optional `moe_gemm_q_gated` in `common/ktq_arch/rad_block_moe_q_ktq.h` (`MoeQKTQ`) for single two-class plain rotated-INT8 (`fmt 10`) routed cohorts via `rad_decl_op_optional` + `rad_op_resolved`, skipping `gated_had_quant_i8g` when active and keeping unfused fallbacks intact.
  - Wired `decl_gated_fold_i8` (`gemm_nt_q_gated`, `M <= 64`) in `MoeQKTQ` (`!sh_gu_ktq && !sh_dn_ktq`) and `common/ktq_arch/rad_block_dflash2_ktq.h` (`Dflash2Ktq`), with host test coverage for decode/verify, `T > 64` fallback, and rotated-INT8 MTP rounds in `plugins/qwen4_ktq/tests/qwen4_ktq_test.cpp`.
- **Per-tensor stock rotated INT8 (`i8a8h`) records across all remaining KTQ architecture plugins (PR #351, Ref #343):**
  - Wired `KtqDenseWeight::is_i8` and `KtqI8In` across `qwen4_ktq` (GDN, QSA, Qwen 4 dense MLP, shared experts, PLE, MTP), `gemma4_ktq` (attention, MLP, shared experts, assistant head), `bailing_ktq` (KDA, MLA, MLP, shared experts, MTP), `nemotronh_ktq`, `nemotron35_embed_ktq`, `hyv4flash` (MLA, dense/shared MLP, DFly2), and `ricursive_ktq`, with shared-input group refusal checks and host unit tests.
- **Opt-in FP32 HyperConn residual stream for Qwen 4 (PR #331):**
  - Added level-2 chained RDNA 4 FP32 HyperConn kernels (`hc_enter_f32`, `hc_read_f32`, `hc_write_f32`, `ple_gate_f32`, `add_f32_bf16`, `gather_rows_f32`) in `plugins/libr4d_qwen4moe/` (`0` spills, `0` private scratch, `0` waterfalls).
  - Added the `f32-residual` plugin option (`auto` / `on` / `off`, plus `RADIANCE_Q4_F32_RESIDUAL` override) and `rad_block_hc_f32.h` in `plugins/qwen4_ktq/` with full host unit tests covering TP, PLE, MTP, DFlash2, dense Qwen 4, and unsupported-configuration refusals.
- **Qwen 4 35B-A3B serving profiles and max-speed TP2 YAML (PR #349, PR #350):**
  - Updated TP1/TP2 serving profiles and speed guidance in `examples/` and added ready-to-run `examples/qwen4-35b-a3b-tp2-fast.yaml`.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.10.1` SDK (Plugin ABI 51, `gfx1201`):**
  - `261/261` targets, `43/43` host unit and ABI 51 claim tests (`104/104` Python tool tests), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `398` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,361` chained kernels (`1,313` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,358` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,896`, `libr4d_qwen4moe.so` `410`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **Clang 24 host verification (`-DKTQ_BUILD_HIP=OFF` against Radiance `v2.10.1` SDK):** `138/138` targets built cleanly and `36/36` host CTests PASS.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `6` packaged `gfx1201` kernel libraries:** `32` unique ELF objects, `2,850` kernels + `64` functions (`8,858,247/8,858,247` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`6/6` PASS).

### Contributors
- [@eddie168](https://codeberg.org/eddie168): Added the opt-in FP32 HyperConn residual stream kernels (`hc_enter_f32`, `hc_read_f32`, `hc_write_f32`, `ple_gate_f32`, `add_f32_bf16`, `gather_rows_f32`) in `libr4d_qwen4moe` and the `f32-residual` option and host test suite in `qwen4_ktq` (PR #331).
- [@keptn42](https://codeberg.org/keptn42): Ported all 16 OOT plugins and tooling to Radiance `v2.10.1` and wired the `v2.10.1` fused `i8a8h` gated folds (`moe_gemm_q_gated` and `gemm_nt_q_gated`) into `MoeQKTQ` and `Dflash2Ktq` (PR #354), extended per-tensor stock rotated INT8 (`i8a8h`) support across all remaining KTQ architecture plugins (PR #351), refreshed the Qwen 4 TP1/TP2 serving profiles and fast YAML (PR #349, PR #350), and verified and packaged `ktq-2.10.1-r0.6.14`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.10.0-r0.6.13...ktq-2.10.1-r0.6.14

## ktq-2.10.0-r0.6.13 (2026-12-16)

> **Radiance `v2.10.0` (Plugin ABI 51) upgrade:** Targets unmodified `stilldeadcode/radiance:2.10.0` (ABI 51). Upgrade Radiance and the plugin tarball together (ABI 51 plugins do not load on Radiance `v2.9.0`). Existing KTQ and EXL3-V3 `.rad` models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Full Radiance `v2.10.0` (Plugin ABI 51) compatibility:** Rebuilt and synced all 16 out-of-tree plugins for stock `stilldeadcode/radiance:2.10.0`, including Qwen 4 causal QSA indexer scoring, KV head-span metadata, `HyperConn` rotated-only activation updates, and DeepSeek-V4.1 vision patch padding.
- **Per-tensor stock INT8 (`i8a8h`) weights alongside KTQ in Qwen 3.5-3.8 (`qwen35_ktq`):** Sensitive trunk linear groups can now mix near-lossless stock rotated INT8 records beside `ktqi` weights in the same `.rad` container, with thread-safe parallel arena-probe naming.
- **Updated Qwen 4 v2 catalog:** Synced `model-catalog.json` with the verified Qwen 4 35B-A3B v2 lineup for `radup`.
- **Clean RDNA 4 binary audit and stock Docker smoke:** Verified `0` errors and `0` warnings across all `2,756` shipped `gfx1201` kernels (`100.0%` decoded), `398` shared ops with `0` schema disagreements, `43/43` host tests, and Docker smoke on unmodified `stilldeadcode/radiance:2.10.0`.

### Added
- **Per-tensor stock rotated INT8 (`i8a8h`) records beside `ktqi` weights in `qwen35_ktq` (PR #344, Ref #343):**
  - Added `KtqDenseWeight::is_i8`, `KtqI8In`, and `ktq_i8_encoding` in `common/ktq_arch/ktq_dense_op.h` so `qwen35_ktq` serves stock `gemm_nt_q` (`i8a8h`) over one `had_quant_act_i8g` pair per shared-input group (`q/k/v`, `qkv/z/ssm_ab`, `gate/up`, `o_proj`, `out_proj`, `down_proj`), refusing mixed groups by name.
  - Replaced `ktq_name` storage with a mutex-guarded, node-based `std::unordered_set<std::string>` pool so parallel arena-probe declares never invalidate string pointers, verified by 6-thread `test_int8_records` in `plugins/qwen35_ktq/tests/qwen35_ktq_test.cpp`.
- **Radiance `v2.10.0` (Plugin ABI 51) port and upstream syncs (PR #346, Ref #345):**
  - Bumped target Radiance version and ABI (`v2.9.0` ABI `50` -> `v2.10.0` ABI `51`) across `radiance-target.json`, CMake `find_package(radiance 51)`, CI workflows, Dockerfiles, and tooling.
  - Removed dropped `HyperConn::pq`/`ps` dummy buffers in `plugins/qwen4_ktq/qwen4_ktq.cpp` and updated `plugins/libr4d_qwen4moe/r4d_hc_bf16.hip` so rotated-only `xrot` outputs (`rq`/`rscale` without plain `q`/`scale`) run cleanly across all fused HC junction paths.
  - Synced `plugins/qwen4_ktq/rad_qsa.h`, `plugins/qwen4_ktq/qwen4_ktq.cpp` (`b_pipe_cu` `{8}` + `tail_wn`, `g.kv_stream_layers`, `rad_kv_group_head_span`, `pid_serial` `control_vector` mask), `plugins/qwen4_ktq/rad_block_ple.h` (`rad_kv_group_head_span`), and `plugins/deepseek41_ktq/ds41_vision.h` (`map_pad` 588 -> 592 patch projection).
  - Synced `plugins/libr4d_qwen4moe/{r4d_rows.cpp,r4d_shapes.cpp,r4d_qsa_score_h16_bf16.hip,tests/libr4d_qwen4moe_host_test.cpp}` with the `v2.10.0` `qsa_score` schema (`ratio` optional param and `pos` optional operand).
  - Added the `rad_kv_group_head_span` stub in `common/tests/arch_fakes.h` and the 4 new `v2.10.0` config keys (`aligner`, `keep-token`, `kv-streaming`, `lora-merge`) in `tools/validate_ci_configs.py`.

### Changed
- **Updated Qwen 4 model catalog entries (PR #342):**
  - Updated `model-catalog.json` Qwen4-35B-A3B entries to the verified v2 lineup.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.10.0` SDK (Plugin ABI 51, `gfx1201`):**
  - `257/257` targets, `43/43` host unit and ABI 51 claim tests (`104/104` Python tool tests), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `398` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,314` chained kernels (`1,266` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,264` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,896`, `libr4d_qwen4moe.so` `316`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `6` packaged `gfx1201` kernel libraries:** `28` unique ELF objects, `2,756` kernels + `56` functions (`8,671,652/8,671,652` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`6/6` PASS).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.10.0`):** verified on `radiance-ktq-ktq-2.10.0-r0.6.13-linux-x86_64-gfx1201.tar.gz` (`bind-tarball` and `overlay-tarball`, default uid and `--user 1000:1000`, `16` OOT plugins active, stock retained, `398` shared ops / `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): Implemented per-tensor stock rotated INT8 (`i8a8h`) support alongside `ktqi` weights in `qwen35_ktq`, fixed `ktq_name` thread safety under parallel arena probes, and added multi-threaded `test_int8_records` coverage and documentation (PR #344).
- [@keptn42](https://codeberg.org/keptn42): Ported all 16 OOT plugins, `libr4d_qwen4moe` HC `xrot` and `qsa_score` schemas, vendored Qwen 4 / DeepSeek-V4.1 headers, and CI/config tooling to Radiance `v2.10.0` (ABI 51) (PR #346), updated the Qwen4-35B-A3B v2 catalog entries (PR #342), and verified and packaged `ktq-2.10.0-r0.6.13`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.12...ktq-2.10.0-r0.6.13

## ktq-2.9.0-r0.6.12 (2026-12-16)

> **Drop-in upgrade for `stilldeadcode/radiance:2.9.0` (Plugin ABI 50):** Replace your plugin folder or tarball and restart. Existing KTQ and EXL3-V3 models continue to load unchanged; no model re-conversion and no YAML changes are required.

### Highlights

- **Smaller host-resident embedding, PLE, and Engram tables (`ktq_hpack` and `int8`):** Large CPU-resident lookup tables in Qwen 4, Qwen 3.5-3.8, Gemma 4, and Hy4-flash can now be stored in per-row `int8` or lossless Huffman-packed `ktq_hpack` format, cutting host table footprint by roughly 30% to 59% with microsecond-range row decode latency.
- **Full stock `rad-convert` compatibility for packed host tables:** Aligned `ktq_hpack` plane layout with stock Radiance encoding validation so unmodified `rad-convert` accepts `ktq_hpack` recipes out of the box.
- **Strict recipe validation for `ktq_hpack`:** Updated CI and standalone recipe checkers to validate `ktq_hpack` parameters (`payload`, `scale`, `group`, `ratio`) before model conversion.
- **Clean RDNA 4 binary audit across all 16 OOT plugins:** Verified `0` errors and `0` warnings across all `2,756` shipped `gfx1201` kernels (`100.0%` decoded) with `43/43` host tests and `104/104` tool tests passing.

### Added
- **Per-row `int8` planes and lossless Huffman `ktq_hpack` host lookup tables (PR #338, Ref #326):**
  - Added the self-contained `ktq_hpack` per-row canonical Huffman codec (`<= 12`-bit codes, 4-KiB decode LUT, CRC32 header, raw-row fallback) in `common/ktqimport/{include/ktq_hpack.h,common/ktq_hpack.c}`.
  - Added the CPU `embed_lookup_packed` op in `plugins/ktqi/{embed_packed.h,embed_packed.cpp}` with unit, ASan+UBSan, and decode/prefill microbenchmark coverage (`plugins/ktqi/tests/embed_packed_test.cpp`).
  - Added the `ktq_hpack` quantizer and oracle decoder in `plugins/ktquant/ktq_quant.cpp` (`ktqquant.so` now advertises `ktqi exl3i ktq_hpack`).
  - Wired shared `KtqHostTable` detection (`common/ktq_arch/ktq_host_table.h`) across `qwen4_ktq` (`token_embd`, PLE, MTP, DFlash2), `qwen35_ktq` (`token_embd`, MTP, DFlash2), `gemma4_ktq` (`token_embd`, `ple_token_embd`, assistant head), and `hyv4flash_ktq` (Engram tables), preserving existing BF16/FP8/F16 tables unchanged.
- **Recipe checker validation for `ktq_hpack` (PR #339, Ref #326):**
  - Updated `tools/validate_ci_configs.py` and `tools/ktq_recipe_check.py` to parse and strictly validate `ktq_hpack` quantizer entries (`payload`, `scale`, `group`, `ratio`) and map them to checkpoint tensors, with new unit tests in `tools/tests/test_release_oot.py` and `tools/tests/test_ktq_recipe_check.py`.

### Fixed
- **Stock Radiance `rad_enc_valid()` contract compliance for `ktq_hpack` (PR #340, Ref #326):**
  - Moved `ktq_hpack` row start offsets to plane 0 (`RAD_PLANE_TILED`, role `"codes"`, `RAD_I64`, `block = [1, cols]` -> `[rows, 1]`, last row terminated by `header.stream_used_bytes`) and `"header"` to plane 1 across `ktq_hpack.{h,c}`, `ktq_host_table.h`, `embed_packed.cpp`, `ktq_quant.cpp`, and host tests so stock `stilldeadcode/radiance:2.9.0` `rad-convert` validates `ktq_hpack` encodings cleanly.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `257/257` targets, `43/43` host unit and ABI 50 claim tests (`104/104` Python tool tests), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `384` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,314` chained kernels (`1,266` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,264` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,896`, `libr4d_qwen4moe.so` `316`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `6` packaged `gfx1201` kernel libraries:** `28` unique ELF objects, `2,756` kernels + `56` functions (`8,669,801/8,669,801` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`6/6` PASS).
- **Sanitizer and stock `rad-convert` checks (PR #338, PR #340):** `embed_packed_test` PASS under ASan + UBSan (`0` errors); stock `stilldeadcode/radiance:2.9.0` `rad-convert --plan-only` accepts `ktq_hpack` encodings with `0` `malformed encoding` errors.

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Implemented per-row `int8` planes and lossless Huffman `ktq_hpack` host tables across `ktqimport`, `ktqi`, `ktqquant`, and the Qwen 4, Qwen 3.5, Gemma 4, and Hy4-flash plugins (PR #338), aligned `ktq_hpack` plane 0 with stock `rad_enc_valid()` (PR #340), added `ktq_hpack` recipe validation in `tools/` (PR #339), and verified and packaged `ktq-2.9.0-r0.6.12`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.11...ktq-2.9.0-r0.6.12

## ktq-2.9.0-r0.6.11 (2026-12-15)

> **Drop-in upgrade for `stilldeadcode/radiance:2.9.0` (Plugin ABI 50):** Replace your plugin folder or tarball and restart. No model re-conversion and no YAML changes are required.

### Highlights

- **Faster Qwen 4 MoE prompt processing on RDNA 4 (R9700):** Improved MoE prefill kernel efficiency (~13% faster down-projection prefill kernels with zero quality change) plus opt-in multi-GPU pipelined prefill tuning for TP2 and PP2xTP2 setups.
- **Higher-precision opt-in Qwen 4 MoE routing (`f32-router`):** Keeps Qwen 4 router logits in full FP32 through top-k selection when enabled, cutting routing quantization noise and lifting native MTP speculative acceptance on long prompts.
- **Model catalog for `radup` and Tier 3 Hy4-flash promotion:** Added a machine-readable model catalog for automatic model discovery, linked all published Hugging Face KTQ repos, and promoted Hy4-flash to Tier 3 (Good Support).
- **Clean RDNA 4 binary audit and repository polish:** Cleared two newly surfaced `radisa --strict` compiler scheduling warnings (`0` errors, `0` warnings across all `2,756` shipped kernels), renamed `plugins/ktqquant` to `plugins/ktquant` (binary `ktqquant.so` unchanged), and restored full README credits.

### Added
- **Opt-in FP32 Qwen 4 MoE router kernels and `f32-router` plugin option (PR #330):**
  - Added level-2 chained `r4d_router_f32.hip` in `plugins/libr4d_qwen4moe` with three distinct-name ops (`router_topk_f32`, `router_topk_scatter_f32`, `router_gemm_topk_scatter_f32`, zero stock shadowing; `8` schemas / `10` rows, `0` disagreements).
  - Wired opt-in `plugin-options: { qwen4_ktq: { f32-router: auto|on|off } }` (default `off`; `auto` reads `RADIANCE_Q4_F32_ROUTER`) across trunk MoE and native MTP layers in `common/ktq_arch/rad_block_moe_q_ktq.h` and `plugins/qwen4_ktq`, with host, claim, and GPU test coverage.
- **Machine-readable `model-catalog.json` for `radup` model discovery (PR #323):**
  - Added root `model-catalog.json` indexing published KTQ model repositories and tiers for `radup`.

### Performance
- **Qwen 4 MoE prefill kernel optimizations and opt-in TP2/PP2xTP2 pipelined SP-HC prefill (PR #333):**
  - Halved `ktqi` `gate_up` int8 prefill LDS (`35.8 -> 17.9 KiB`, `2 WGs/CU`) via single-buffered `s_a` with VGPR prefetch and added an 8-wave `CBG=2` (`256 cols/WG`) prefill specialization for `moe_ktq_down` and `moe_ktq_down_gather` (`-13%` kernel time on R9700, `12 -> 24 waves/CU`, `0` spills, `0` KLD delta).
  - Added opt-in two-stream pipelined prefill (`RADIANCE_Q4_PREFILL_PIPE=1`, default `0`) with overlapped Sequence-Parallel HyperConn (`RADIANCE_Q4_SP_HC=1`) and fused `hc_write_read` (`RADIANCE_Q4_PREFILL_WREAD=1`) for TP2 and PP2xTP2 stages in `qwen4_ktq`, documented in `docs/ENVIRONMENT.md` with host unit tests.

### Fixed
- **Cleared `radisa --strict` `ALU_WAIT_TTMP` warnings in `ktqi_moe_gemm_kernel` (PR #335):**
  - Materialized `blockIdx.x`, `blockIdx.y`, and (when `KS` is enabled) `blockIdx.z` into plain SGPRs at `ktqi_moe_gemm_kernel` entry and threaded them through `ktqi_moe_gemm_body` and `moe_pass`, eliminating the two `ALU_WAIT_TTMP` review findings on `RateInt<3|6,0>` while keeping `0` spills, `0` private scratch, and `0` waterfalls across all `1,896` `ktqi.so` kernels.
- **CI readiness gate for docs-only commits and shared-expert guard (PR #320, PR #321):**
  - Updated `tools/check_release_ready.py` to accept skipped path-filtered CI contexts when the combined status is `success` with at least one passing check and zero pending or failed checks.
  - Checked `wt_sh_gu.is_ktqi` for optional `w.aq_in` in `common/ktq_arch/rad_block_moe_q_ktq.h`.

### Changed
- **Plugin directory rename, deduplication, Tier 3 Hy4-flash promotion, and documentation updates (PR #319 Closes #38, PR #321 Ref #42, PR #324 Ref #91, PR #327, PR #328, PR #329):**
  - Renamed `plugins/ktqquant/` to `plugins/ktquant/` across CMake, recipes, docs, and tools while keeping the installed binary name `quantizers/ktqquant.so` unchanged for drop-in compatibility.
  - Wired configurable `Config::sh_first_rows`, shared `KtqAq` handling, `issue_ktq_proj_rows(..., out_r0)` deduplication in `gemma4_ktq`, and shared trellis header/tile helpers in `plugins/ktquant/ktq_quant.cpp`.
  - Promoted Hy4-flash from Tier 4 (WIP) to Tier 3 (Good Support), restored the full Credits and License list in `README.md`, linked published Ripple-65B, Qwen 4, and Ling Hugging Face KTQ repositories, and documented `keptn42/ktq-tooling` and the shared artifact layout.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `252/252` targets, `42/42` host unit and ABI 50 claim tests (`103/103` Python tool tests), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `384` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,314` chained kernels (`1,266` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,264` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,896`, `libr4d_qwen4moe.so` `316`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `6` packaged `gfx1201` kernel libraries:** `28` unique ELF objects, `2,756` kernels + `56` functions (`8,669,801/8,669,801` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`6/6` PASS).
- **Live R9700 (`gfx1201`) GPU verification (PR #330 and PR #333):** `libr4d_qwen4moe_gpu_test` PASS (`max_ulp=0` across `router_*_f32` parity, bf16-collision, EP/protect, and `chain=0/1` checks), `ktqi_moe` GPU suite PASS, `Qwen4-35B-A3B` `eval160_qwen4_v2` KLD parity (`0.02071` vs `0.02049`), `m700-mtp` `f32-router` KLD (`0.013423 -> 0.009785`, `-27.1%`) with interleaved ABBA speed (`+0.9%` overall, `+5.8%` at 13.3K context), and full 300 W BetterBench (`420.1 tok/s` combined, `997.5 tok/s` at `c=8`).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** verified on `radiance-ktq-ktq-2.9.0-r0.6.11-linux-x86_64-gfx1201.tar.gz` (`16` OOT plugins active, stock retained, `384` shared ops / `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@eddie168](https://codeberg.org/eddie168): Authored the opt-in f32 Qwen 4 MoE router kernels (`r4d_router_f32.hip`), `f32-router` ABI 50 plugin option, host/GPU tests, and KLD/ABBA verification across `libr4d_qwen4moe` and `qwen4_ktq` (PR #330).
- [@keptn42](https://codeberg.org/keptn42): Implemented and R9700-verified the `ktqi` MoE prefill LDS/CBG=2 optimizations and opt-in TP2/PP2xTP2 pipelined SP-HC prefill (PR #333), cleared the `ktqi_moe_gemm_kernel` `radisa --strict` `ALU_WAIT_TTMP` warnings (PR #335), added `model-catalog.json` (PR #323), renamed `plugins/ktqquant` to `plugins/ktquant` (PR #329), deduplicated common/Gemma 4/ktquant helpers (PR #321), fixed skipped CI context handling in `check_release_ready.py` (PR #320), promoted Hy4-flash to Tier 3 and updated credits and HF/tooling links (PR #319, PR #324, PR #327, PR #328), and packaged and verified `ktq-2.9.0-r0.6.11`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.10...ktq-2.9.0-r0.6.11

## ktq-2.9.0-r0.6.10 (2026-12-12)

> **Upgrade note (Radiance `v2.9.0` / Plugin ABI 50):** Targets unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50) with `radiance-ktq-ktq-2.9.0-r0.6.10-linux-x86_64-gfx1201.tar.gz` tarballs (`16` OOT plugins) plus `plugin-manifest.json` (`radup` schema v1).

### Added
- **One-command `PP2xTP2` Docker Compose stack, dual-stage proxy, and single-YAML configs (PR #298, Closes #296):**
  - Added `tools/pp2_proxy.py` (with mid-stream client hangup drain, deterministic Stage-0 join on non-streaming responses, and unit tests in `tools/tests/test_pp2_proxy.py`), single-YAML `examples/pp2xtp2/` configs, and Docker Compose launch recipes synced to `hugypufy/radiance:pp2xtp2` (`v2.9.0`, `kDraft = 16`, integrated batch split).
- **Parallel `radisa` ELF binary ISA audit and CI workflow speedup (PR #300, Closes #295):**
  - Added `tools/radisa_audit_oot.py` with content-addressed ELF result caching and shared multiprocessing kernel fan-out across worker cores (`2,704` kernels audited in `0.68 s` cached), and streamlined Codeberg CPU CI jobs for PR turnaround.

### Performance
- **`ktqi` R9700 wave-budget, multi-rate MoE cohorts, DPP, and `lds_barrier` optimizations (PR #312 Closes #306, PR #315 Closes #309):**
  - Resolved the remaining R9700 2048-wave scheduling cliff (`MATS=2` `gate_up` K-split capped at 256 WGs = 2,048 waves; exact pigeonhole supremum `ktqi_moe_max_units`; `ksn=2/4` on Qwen 4 `nkb>=16` and `ksn=2` on Gemma 4 EP4 `down`), lowered `moe_ktq_down` DNG coarsening from `ncb>=20` to `ncb>=16`, disabled unused `DBUF` at `MT=1` in `moe_i8_pass`, skipped dead `JOIN`/`JOIN3` weight loads in `NT_LOADW`, and set `amdgpu_waves_per_eu(6, 6)` on `ktqi_a8_gemmd_64_kernel`.
  - Wired VALU DPP shuffles and `lds_barrier()` across `ktqi` decode kernels and ported multi-rate MoE cohort dispatch while keeping `0` spills, `0` private scratch, and `0` waterfalls across all `1,872` `ktqi.so` kernels.
- **`libr4d_qwen4moe` BF16 WMMA HyperConn Form G/S, `kPipe` de-spill, and QSA `h16` WMMA (PR #303, Closes #301):**
  - Landed BF16 WMMA HyperConn Form G/S (`hc_read_g_down_bf16`, `hc_read_s_down_bf16`), `hc_up_w_bf16`, `kPipe` register de-spill, and Wave32 WMMA `qsa_score_h16`, hardened for OOT GFX12 chain scalar cache coherence (`r4dchain`), `kMaxSplits=128`, and 58 KiB LDS bounds (`0` spills / `0` private scratch / `0` waterfalls across `288` kernels).
- **`qwen4_ktq`, `qwen35_ktq`, `gemma4_ktq`, `bailing_ktq`, and `nemotronh_ktq` end-to-end serving speedups (PR #313 Closes #307, PR #316 Closes #311, PR #263 Closes #254, PR #264 Ref #255, PR #266 Ref #256, PR #317 Closes #203, Closes #100):**
  - Synced `v2.9.0` pipelined prefill across `qwen4_ktq` and `qwen35_ktq`, added wildcard `ktq.act.*`/`exl3.act.*` support (`int8_verify` verified on 2x R9700 TP2 at `+5.0%` `c=1` and `+4.2%` `c=4` with 100% greedy parity, Closes #100), enabled TP2/TP4 prefill `moe_ktq_down_gather`, gated QSA prefetch to decode, and skipped harmful prefetches on nontemporal `ktqi` trunk weights.
  - Enabled `gemma4_ktq` `T>=65` `moe_ktq_down_gather`, `join_add_scale`, PLE/MoE `declare_sandwich` AQ norms, fused model epilogue `j_last`, KTQ `output.weight` with TP2+ `R16` `decl_ktq_proj_span` + `all_gather`, and `ktqi_rerank` for 2-bit DFlash2 heads (Closes #203).
  - Wired fused chained `router_sigmoid_group_topk_scatter` in `libr4d_bailing`, dual-view MLA scratch, `R16` head span, `MoeNorm` AQ, and `state_f16_ok` in `bailing_ktq`, plus TP2 `ar_rmsnorm`, `int8_verify`, `down_gather`, and span passes in `nemotronh_ktq`.

### Fixed
- **GFX12 chain scalar D-cache coherence (`PR #1104` parity) and `lds_barrier()` waitcnt hardening (PR #304 Closes #302, PR #299 Closes #297):**
  - Added `r4d_chain_flush_scalar()` (`s_dcache_inv` + `s_wait_kmcnt 0`) ahead of reading `RadChainRec` at kernarg offset `992` on GFX12 across `common/r4d_chain.h` and `plugins/ktqi/ktqi_chain.hip.h`, enforced by Rule 1 in `tools/chain_scalar_audit_oot.py`.
  - Added explicit `s_wait_dscnt 0` before `s_barrier` in every `lds_barrier()` helper across all kernel plugins, moved `ktqi_mad_gemv_body` `s_arrived` into dynamic LDS (`+16 B`, zero static `__shared__`), and eliminated IHC/AR register spills in `libr4d_hy4flash`.
- **Stability and ABI 50 correctness fixes across `ktqi`, `libr4d_*`, and architecture plugins (PR #312, PR #313, PR #314 Closes #310, PR #316):**
  - Expanded `ktqi` K-split and A8D slot bitmaps from `64` to `256` slots (`ktqi_slot_test`), disabled chain corruption on `R16` row slices (`sq.chain=0` + shared `kctr_key`), added `_mod4` OOB/tail guards and graceful `moe-mode` fallback on AUTO arenas.
  - Fixed `libr4d_qwen4_prefill` `r4d_attn_qsa_pair_i8.hip` OOB page load (`safe_blk[v_key >> 2]`, `kMaxSplits=64`), `rad_block_moe_q_ktq.h` multi-pass DNG tail drop and 2 GiB row clamp, `qwen4_ktq` `b_inj`/`b_inj2` `rad_buf_concurrent` arena aliasing, `use_swa` handling, and `deepseek41_ktq` default `RAD_CHAIN_ALWAYS`.

### Changed
- **Repository hygiene, slimmed root README, and `libr4d_hy4flash` dead-kernel strip (PR #308 Closes #305, PR #314 Closes #310):**
  - Slimmed `README.md` (`165 -> 95` lines), removed 14 obsolete docs/headers (`-4,986` lines), retired redundant `libr4d_hy4flash` kernels (`405 -> 300` kernels, `0` private scratch, `0` waterfalls), and synced all plugin READMEs and templates to Radiance `v2.9.0` (ABI 50).

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `251/251` targets, `42/42` host unit and ABI 50 claim tests (`102/102` Python tool tests, `5` skipped), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `384` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,300` chained kernels (`1,252` keep `s_dcache_inv`, `48` skip, `0` unflushed `s[0:1]` loads, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,212` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,872`, `libr4d_qwen4moe.so` `288`, `libr4d_bailing.so` `24`, `libr4d_ricursive.so` `20`, `libr4d_qwen4_prefill.so` `8`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`300` kernels, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 strict binary ISA audit (`tools/radisa_audit_oot.py --strict`) across all `6` packaged `gfx1201` kernel libraries:** `27` unique ELF objects, `2,704` kernels + `54` functions (`8,485,120/8,485,120` instructions decoded, `100.0%`), **`0` errors, `0` warnings, `0` incomplete** (`6/6` PASS).
- **Live R9700 (`gfx1201`) GPU verification:** `14/14` GPU CTests PASS (`ktqi_gpu_test`, `ktqi_moe`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `embed_ktqi_gpu_test`, `libr4d_qwen4moe_gpu_test`, `libr4d_qwen4_prefill_gpu_test`, `libr4d_bailing_gpu_test`, `libr4d_hy4flash_gpu_test`, `libr4d_ricursive_gpu_test`), `6/6` live `stilldeadcode/radiance:2.9.0` TP2/TP1 model smokes PASS (`Qwen4-35B-A3B` `m594` + DFlash2, `MedGemma-2-26B-A4B` + DFlash, `MedGemma-2-E4B` PLE, `Ling-3.1-Air-VL` KDA `f16` + prefix-cache checkpoint parity, `Hy4-flash` + DFly2, `Ripple-65B-Preview` `m500` + DFlash2), plus `Qwen4-35B-A3B` `m464` TP2 `int8_verify` A/B (`+5.0%` `c=1`, `+4.2%` `c=4`, 100% greedy parity).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** verified on `radiance-ktq-ktq-2.9.0-r0.6.10-linux-x86_64-gfx1201.tar.gz` (`16` OOT plugins active, stock retained, `384` shared ops / `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Code000](https://codeberg.org/Code000) ([GitHub](https://github.com/Code000-211)): Contributed the `s_wait_dscnt 0` `lds_barrier()` fix, `ktqi_mad` dynamic LDS `s_arrived`, and `libr4d_hy4flash` IHC/AR register de-spills (#297 / PR #299); authored the `libr4d_qwen4moe` BF16 WMMA HyperConn Form G/S, `hc_up_w_bf16`, `kPipe` de-spill, and QSA `h16` WMMA base kernels (#301 / PR #303); and reported the R9700 2048-wave scheduling cliff finding folded into #309 / PR #315.
- [Deadcode](https://codeberg.org/StillDeadcode): Authored the upstream Radiance `PR #1104` GFX12 `r4d_chain_flush_scalar()` fix ported to all OOT chain headers in #302 / PR #304.
- [@keptn42](https://codeberg.org/keptn42): Implemented and R9700-verified the one-command `PP2xTP2` Docker Compose stack and `pp2_proxy.py` (PR #298), parallel `radisa_audit_oot.py` and CI speedup (PR #300), GFX12 chain scalar-cache Rule 1 audit and port (PR #304), repository hygiene and slim README (PR #308), `ktqi` 256-slot/MoE stability, wave-budget tuning, VALU DPP, and multi-rate cohorts (PR #312, PR #315), OOT hardening of `libr4d_qwen4moe` WMMA HC/QSA (`r4dchain`, `kMaxSplits=128`, 58 KiB LDS bounds, PR #303), `libr4d_hy4flash` dead-kernel strip and Tier 3/4 fixes (PR #314), `qwen4_ktq`/`qwen35_ktq`/`gemma4_ktq`/`bailing_ktq`/`nemotronh_ktq` stability, prefill, `int8_verify`, DNG, and `R16` head-span optimizations (PR #263, PR #264, PR #266, PR #313, PR #316, PR #317), and packaged and verified `ktq-2.9.0-r0.6.10`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.9...ktq-2.9.0-r0.6.10

## ktq-2.9.0-r0.6.9 (2026-12-12)

> **Upgrade note (Radiance `v2.9.0` / Plugin ABI 50):** Targets unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50) with `radiance-ktq-ktq-2.9.0-r0.6.9-linux-x86_64-gfx1201.tar.gz` tarballs (`16` OOT plugins, now including `architectures/nemotron35_embed_ktq.so`) plus `plugin-manifest.json` (`radup` schema v1).

### Added
- **Opt-in `PP2xTP2` pipeline parallelism in mainline plugins (PR #284, Closes #245, #283):**
  - Added opt-in 2-stage `PP2xTP2` support (`common/ktq_arch/rad_pipe_relay.h`, `-DKTQ_ENABLE_PP2XTP2=ON`, gated at runtime by `RADIANCE_KTQ_PP2XTP2=1` + `RADIANCE_PIPE_STAGE=0/2|1/2`) across `qwen4_ktq`, `gemma4_ktq`, `ricursive_ktq`, and `bailing_ktq`, including Stage-1 zero-weight passthrough multimodal encoders, `docs/PP2XTP2.md`, and `examples/pp2xtp2/`.
  - Preserves 100% identical stock single-process behavior with zero overhead when `RADIANCE_PIPE_STAGE` is unset.
- **Nemotron-3.5 Embed and Rerank KTQ architecture plugin (`nemotron35_embed_ktq.so`, PR #286, Closes #285):**
  - Added `plugins/nemotron35_embed_ktq` (`mistral3 @ ktq, exl3`, bidirectional `TP1`, zero KV cache, `a8g128` AQ prefill, BF16 Pixtral vision tower), `nemotron-3.5-embed-8b-ktq.recipe`, and `examples/nemotron35-{embed,rerank}-8b-tp1.yaml` as the 16th packaged OOT plugin.
- **Release `plugin-manifest.json` and `radup` design spec (PR #268):**
  - Added `tools/generate_plugin_manifest.py`, release tarball manifest emission in `tools/package_release.sh`, artifact validation in `tools/check_release_ready.py`, and `docs/designs/radup.md`.
- **`hyv4flash` dual `ktq` and `exl3` architecture claims (PR #281, Closes #279):**
  - Registered `("hyv4flash", "ktq")` and `("hyv4flash", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` alongside the legacy unquantised claim for seamless container migration.

### Performance
- **`ktqi` RDNA 4 (`gfx1201`) decode and prefill optimizations (PR #289, Closes #287):**
  - Guarded `ks_slices()` in `plugins/ktqi/nt.c` against the RDNA 4 2048-wave scheduling cliff (`down` `5120x17408`: `ks=13 -> 12`, `-3.7%` to `-4.9%` cold decode latency; `Qwen3.8-27B TP2` `+2.0%` at `c=1`, `+2.7%` aggregate / `+6.5%` per-stream at `c=4`) and raised narrow-`N` `min_blocks` from `2` to `4` (`attn_k`/`attn_v`: `ks=20 -> 10`, `-1.0%` to `-12.4%` cold decode latency).
  - Added 4-wave `64x128` (`PWA=1`) A8 prefill tiles in `ktqi_a8_gemm.hip` and `ktqi_a8_prep.hip` when `gm128 * gn < 64` (`attn_k`/`attn_v`: `-15.4%` to `-16.6%` at `M=256`, `-5.3%` to `-5.6%` at `M=512`), keeping `0` spills and `0` regressions.
  - Recycled per-output KS/A8 counter slots via `rad_plugin_freed()` in `test_twopass.hip` (`2163/2163` PASS in both fused and `--nofuse` modes) and added `--chunk-mb` / `--a8min` flags to `bench_twopass.hip`.

### Fixed
- **Eliminated all 44 `radisa check --strict` warnings across all 6 shipped GPU kernel libraries (PR #275, Closes #274):**
  - Resolved all 3 `ALU_WAIT_TTMP` warnings in `ktqi.so` and all 36 `SCRATCH_USE` (`72 B -> 0 B` private scratch) plus 5 `UNINITIALIZED_READ` warnings in `libr4d_hy4flash.so`, reducing `libr4d_hy4flash` SGPR-lane spills from `24` to `8`.
- **Retired redundant stock kernel shadows and example allowlists (PR #278 Closes #277, PR #280 Closes #276):**
  - Removed hardcoded `server.kernels:` allowlists from 6 pure-`ktqi` serving examples (adding `libgeneric` to delta-kernel examples) so stock `libgeneric` and `glm` stay available in multi-model servers.
  - Retired stock-duplicated `dflash_conv_had_quant_i8g` and `dflash_conv_add_rmsnorm` from `libr4d_ricursive.so` (`-800` lines, `-16` redundant kernels, `rad-schemas` shared ops `388 -> 386` with `0` disagree).

### Changed
- **Promoted Ripple-65B-Preview to Tier 3 Good Support and tightened documentation (PR #288, PR #282):**
  - Promoted `ricursive_ktq` / Ripple-65B-Preview to Tier 3 in `README.md` and `plugins/ricursive_ktq/README.md`, and audited repository documentation to `v2.9.0` (ABI 50) in STE01 prose.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `252/252` targets, `42/42` host unit and ABI 50 claim tests (`93/93` Python tool tests), `13/13` isolated per-plugin `Release` builds PASS, `rad-schemas` `386` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,244` chained kernels (`1,169` keep `s_dcache_inv`, `75` skip, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,024` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,872`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `20`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls) plus `libr4d_hy4flash.so` (`405` kernels, `0` VGPR spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 strict binary ISA audit (`radisa check --strict`) across all `6` packaged `gfx1201` kernel libraries:** `2,621` kernels + `54` functions (`8,363,304/8,363,304` instructions decoded, `100.0%`), **`0` errors, `0` warnings** (`6/6` PASS).
- **Live R9700 (`gfx1201`) GPU verification:** `9/9` `ktqi` GPU CTests PASS (`366.4 s`, including `ktqi_twopass` and `ktqi_twopass_nofuse` `2163/2163`), `libr4d_hy4flash_gpu_test` PASS, `libr4d_ricursive_gpu_test` PASS, plus 12 end-to-end A/B server runs (`Qwen4-35B-A3B` `m464` across `TP1`/`TP2`/`TP4`/`PP2xTP2` with bit-exact greedy parity and `Qwen3.8-27B` `TP1`/`TP2`).
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** verified on `radiance-ktq-ktq-2.9.0-r0.6.9-linux-x86_64-gfx1201.tar.gz` (`16` OOT plugins active, stock retained, `386` shared ops / `0` disagree, `plugin-manifest.json` validated).

### Contributors
- [@Code000](https://codeberg.org/Code000) ([GitHub](https://github.com/Code000-211)): Reported the RDNA 4 `ktqi` decode 2048-wave cliff, narrow-`N` split-K, and prefill occupancy findings (#287 / PR #289) and authored `radiance-rdna4-isa-suite` (`radisa`) checks that uncovered the 44 `gfx1201` warnings resolved in #274 / PR #275.
- [@hugypufy](https://codeberg.org/hugypufy) and [@CyberMonkey](https://codeberg.org/CyberMonkey): Authored the upstream `hugypufy/radiance` (`pp2xtp2`) pipeline-parallelism relay prototype adapted as opt-in `PP2xTP2` support across KTQ plugins (PR #284).
- [@keptn42](https://codeberg.org/keptn42): Implemented and R9700-verified the `ktqi` decode/prefill optimizations (PR #289, Closes #287), eliminated all 44 `radisa check --strict` warnings (PR #275, Closes #274), retired redundant kernel shadows and example allowlists (PR #278, PR #280), added `hyv4flash` dual claims (PR #281), integrated opt-in mainline `PP2xTP2` (PR #284), added `nemotron35_embed_ktq` (PR #286), emitted `plugin-manifest.json` and the `radup` spec (PR #268), promoted Ripple-65B to Tier 3 and audited docs in STE01 (PR #288, PR #282), and packaged and verified `ktq-2.9.0-r0.6.9`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.8...ktq-2.9.0-r0.6.9

## ktq-2.9.0-r0.6.8 (2026-12-11)

> **Upgrade note (Radiance `v2.9.0` / Plugin ABI 50):** Targets unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50) with `radiance-ktq-ktq-2.9.0-r0.6.8-linux-x86_64-gfx1201.tar.gz` tarballs (`15` OOT plugins, now including `architectures/deepseek41_ktq.so`).

### Added
- **DeepSeek-V4.1-Flash KTQ architecture plugin (`deepseek41_ktq.so`, PR #238):**
  - Added community-contributed `plugins/deepseek41_ktq` claiming `("deepseek41", "ktq")` and `("deepseek41", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS` (never shadows stock `deepseek41.so`).
  - Supports 4-class `_mod4` ETP (`RADIANCE_DS41_ETP=1`) for 512 routed experts, mixed GGUF + KTQ containers (`LICENSES/MIT-ggml.txt`), native `mxfp4a8` DSpark (`blk.40`), `L.e_gather` arena-lending fix, ABI 50 `rad_decl_op_optional` fusion probing, and Radiance `v2.9.0` `#999`/`#1000` parity.
  - Packaged `architectures/deepseek41_ktq.so` as the 15th OOT plugin (`12/12` isolated per-plugin `Release` builds in `tools/verify_oot.sh` and CI, verified in `tools/smoke_docker_oot.sh`).
- **ABI 50 `plugin-options:` and `ktqi` performance improvements (PR #261, PR #267, Ref #257):**
  - Halved `ktqi_mad_gemv_kernel` LDS usage to 8 KiB, enabled `JOIN` and `JOIN3` fractional-rate loads, and enabled INT8 WMMA `MT=1` `DBUF`.
  - Added smooth decode MoE K-split (`48 -> 8, 96 -> 4, 128 -> 2` plus narrow-`N` `down`), density-aware 128/512-expert `rw` guard, ABI 50 `plugin-options:` (`moe-mode`, `moe-h-a8`, `moe-i8-wide-mult`, `moe-ksn`), and runtime validation hardening across `ktqi` while keeping `0` spills, `0` private scratch, and `0` waterfalls across all `1,859` `ktqi.so` kernels.
- **`bailing_ktq` MTP and MoE serving optimizations (PR #252):**
  - Skipped dead MTP prefill attention (`kv_only`), wired deterministic int32 `moe_ktq_down_gather`, and enabled TP2/TP4 `shared_one` shared-expert dispatch.

### Changed
- **Pruned `libr4d_hy4flash.so` to pure OOT delta ops (PR #265, Closes #253):**
  - Stripped 78 stock `v2.9.0` duplicate kernel rows and 10 dead HIP units from `plugins/libr4d_hy4flash`, leaving 12 Hy4-unique ops (19 rows, `0` stock overrides).
- **Documentation, SPDX headers, and shared `r4d_chain.h` cleanup (PR #269, PR #270, PR #271, PR #272, Closes #132):**
  - Removed obsolete Hy4 `v2.6.0` vision and chat-template workarounds (`Ref #12`), aligned all 15 plugin READMEs and serving YAML headers to stock Radiance `v2.9.0` (ABI 50) and STE01 wording, added SPDX headers and upstream derivation markers across the repository, unified `common/r4d_chain.h`, and removed redundant per-plugin `NOTICE` stubs.

### Fixed
- **`ktqi` MoE P0 correctness guards (PR #258):**
  - Fixed MoE scratch sizing bounds, `KTQI_MOE_H_A8` `down_gather` mode handling, `top_k >= 9` int32 accumulator wrap protection, and multi-pass all-reduce fold correctness.
- **`libr4d_*` delta kernel concurrency and bounds guards (PR #251):**
  - Guarded stateful `hc_*` concurrency and KV block-table bounds across `libr4d_qwen4moe`, `libr4d_hy4flash`, `libr4d_bailing`, `libr4d_qwen4_prefill`, and `libr4d_ricursive`.
- **Architecture plugin KTQ prefetch clamp and `v2.9.0` parity guards (PR #250):**
  - Clamped KTQ weight prefetch byte counts in `decl_prefetch` and aligned `v2.9.0` parity guards across architecture plugins.

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `243/243` targets, `39/39` host unit and ABI 50 claim tests (`89/89` Python tool tests), `12/12` isolated per-plugin `Release` builds PASS, `rad-schemas` `388` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,216` chained kernels (`1,141` keep `s_dcache_inv`, `75` skip, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `2,027` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,859`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 binary ISA audit (`radisa` with `libLLVM.so`) across all `6` packaged `gfx1201` kernel libraries:** `27` unique `gfx1201` objects, `2,552/2,552` kernels decoded (`100.0%`, `47,573,092` bytes), `0` ISA errors.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** bind-mount and `Dockerfile.overlay` checks PASS under default uid and `--user 1000:1000` (`15` OOT plugins active, stock retained, `388` shared ops / `0` disagree, `radiance --help` OK).

### Contributors
- [@Nunze](https://codeberg.org/Nunze): Contributed the `deepseek41_ktq` DeepSeek-V4.1-Flash KTQ architecture plugin with 4-class `_mod4` ETP, mixed GGUF + KTQ support, native `mxfp4a8` DSpark, `L.e_gather` arena-lending fix, ABI 50 `rad_decl_op_optional` probing, and `v2.9.0` `#999`/`#1000` parity (PR #238).
- [@keptn42](https://codeberg.org/keptn42): Fixed `ktqi` MoE P0 correctness (PR #258), `libr4d_*` concurrency and bounds guards (PR #251), and architecture prefetch byte clamp / `v2.9.0` parity (PR #250); delivered `ktqi` 8 KiB LDS `mad_gemv`, `JOIN`/`JOIN3`, `MT=1 DBUF`, smooth MoE K-split, and ABI 50 `plugin-options:` (PR #261, PR #267, Ref #257); optimized `bailing_ktq` MTP and TP2/4 `shared_one` (PR #252); stripped 78 stock duplicate rows from `libr4d_hy4flash` (PR #265, Closes #253); audited all plugin docs, examples, and SPDX/derivation headers (PR #269, PR #270, PR #271, PR #272 / Closes #132); and packaged and verified `ktq-2.9.0-r0.6.8`.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.7...ktq-2.9.0-r0.6.8

## ktq-2.9.0-r0.6.7 (2026-12-11)

> **Upgrade note (Radiance `v2.9.0` / Plugin ABI 50):** Targets unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50) with `radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz` tarballs (`14` OOT plugins).

### Fixed
- **Fix `libr4d_hy4flash` `dsa_query` shadowing crash on `ernie55` (PR #246, Closes #244):**
  - Removed stale stock-shadowing `dsa_query_fp8`, `dsa_pool_fp8`, and 32-head FP8 `dsa_score_fp8` kernel rows from `plugins/libr4d_hy4flash/r4d_rows.cpp` so stock `libgeneric.so` and `libr4d.so` serve `ernie55` without `RAD_E_SHAPE` crashes at step 0, while keeping Hy4-unique `dsa_query_i8` and `h16` / `i8` scorer rows.
  - Added multi-head `[T, H*128]` flattening to `plugins/libr4d_hy4flash/r4d_dsa.hip` (`r4d_dsa_query_i8`), added `libgeneric` to `examples/hy4-flash-tp{2,4}.yaml`, `plugins/libr4d_hy4flash/README.md`, and `tools/validate_ci_configs.py`, and added a GPU regression test in `libr4d_hy4flash_gpu_test.hip` (`6/6` RDNA 4 GPU CTests PASS, bit-exact `max_qdiff=0`).
  - Credited `@aex90832` in `CONTRIBUTORS.md` for reporting and reproducing #244.
- **Probe optional fused DFlash2 and trunk ops via `RAD_OP_OPT` (PR #248):**
  - Switched optional fused op probes in `common/ktq_arch/rad_block_dflash2_ktq.h`, `common/ktq_arch/ktq_fuse.h`, `plugins/gemma4_ktq/gemma4_ktq.cpp`, and `plugins/ricursive_ktq/ricursive_ktq.cpp` from `RAD_OP` / `rad_decl_op` to `RAD_OP_OPT` / `rad_decl_op_optional` (matching stock Radiance `v2.9.0`).
  - Fixes startup aborts (`Program::device_holes`) when serving 2-tap FP8-act DFlash2 models (such as Qwen 3.8 27B) with all 14 OOT plugins loaded (`libr4d_ricursive.so` declares 4-tap-only `dflash_conv_quant_fp8`).
  - Added `optional` op tracking in `common/tests/arch_fakes.h` and a regression test in `gemma4_ktq_test`.

### Added
- **ABI 50 mid-prefill recurrent prefix checkpoints (`ckpt_snap_ok`) across `qwen35_ktq`, `bailing_ktq`, and `nemotronh_ktq` (PR #247, Ref #97):**
  - Wired `out->ckpt_snap_ok = 1`, `batch->ckpt_cut` / `batch->ckpt_cu` 2-piece prefill splits, and `rad_ckpt_snap` in `plugins/qwen35_ktq/rad_block_gdn_ktq.h` (GDN), `plugins/bailing_ktq/bailing_ktq.cpp` (KDA), and `plugins/nemotronh_ktq/nemotronh_ktq.cpp` (Mamba2), plus claim and host step lint tests.
  - Updated `docs/FEATURE_PARITY.md` to stock Radiance `v2.9.0` (Plugin ABI 50).
  - Live RDNA 4 TP2 verification (`checkpoint-interval: 512`, `checkpoint-slots: 16`, `prefill-tail-snapshot: on`) against `--no-prefix-cache`: `bailing_ktq` (`Ling-3.0-Flash-Sante`, `3,584` cached tokens) hit **4/4 exact greedy match** (`0.514-0.551 s` cached vs `1.073-1.128 s` uncached, `2.08x` faster); `qwen35_ktq` (`Qwen3.8-27B`, `1,536` cached tokens) hit **3/4 exact + 4/4 factual parity** (`0.997-1.039 s` cached vs `1.193-1.215 s` uncached).
- **`--weight-prefetch` (`prefetch_beside`) support in `hyv4flash` (PR #249, Closes #101):**
  - Declared optional next-block weight prefetch ops (`12 MiB` cap, disabled at TP1 or under `--weight-prefetch off`) ahead of trunk TP collectives (both fused `Junction` and unfused `all_reduce` fallback) for decode/verify steps up to 32 tokens, with full host test coverage (`hyv4flash_test`).
  - Flipped the final `NEXT` row in `docs/FEATURE_PARITY.md` (`hyv4flash` Weight Prefetch Control) to `YES`.
  - Live RDNA 4 TP2 verification on `Hy4-Flash` (`tp-wire: exact`, DFly2 coupled depth 5, `i8` KV): **3/3 exact greedy parity** between `--weight-prefetch on` and `off` (`p1_math`: `124.5` vs `123.2 tok/s`, `p2_code`: `99.2` vs `97.8 tok/s`, `p3_fact`: `90.2` vs `89.1 tok/s`; `c=4`: `253.3` vs `257.6 tok/s`).
- **CI and release automation improvements (PR #243, Closes #242):**
  - Added PR concurrency cancellation, fail-safe docs-only fast path (`tools/ci_change_filter.py`), parallel unlocked Docker smoke + `radisa` `coverage.json` gate in `tools/auto_release_gate.sh`, risk classification in `tools/upstream_watch.py`, `tools/check_release_ready.py`, `tools/create_draft_release.py`, and `docs/AUTOMATION.md`.

### Verified
- **Live R9700 (`stilldeadcode/radiance:2.9.0`, `gfx1201`) promotion and feature gates closed:**
  - `#23` (`qwen35_ktq` TP2 on `Qwen3.8-27B`): `chain=1` vs `RADIANCE_NO_CHAIN=1` **3/3 exact match** (`c1=68.7 tok/s` `+7.3%`, `c8=263.4 tok/s` `+2.5%`, `pp8k=1,255.1 tok/s`), OpenAI tool calls PASS, `14,275`-token needle PASS.
  - `#37` (`gemma4_ktq` `Gemma 4 26B-A4B` MoE TP1/TP2): `tp1_df` `c1=154.8` / `c8=591.4 tok/s`, `tp2_ws` `c1=238.5` / `c8=727.8` / `pp8k=9,771.9 tok/s` (**3/3 exact match** vs `tp1_df`), `tp2_ep` (`RADIANCE_EXPERTS_WHOLE=1`) `c1=244.1` / `c8=742.8 tok/s`, tool calls PASS, thinking ON/OFF PASS, `16,299`-token needle PASS.
  - `#101` (`hyv4flash` `--weight-prefetch` TP2) and `#97` (`qwen35_ktq` + `bailing_ktq` `ckpt_snap_ok` TP2) verified as detailed above; TP2 v2.9.0 live numbers also recorded on `#38` (`Ripple-65B-Preview`: DFlash2 coupled vs no-spec **3/3 exact match**, `c1=39.2`, `c8=140.7`, `pp8k=1,123.7 tok/s`, `11,240`-token needle PASS) and `#40` (`Ling-3.0-Flash-Sante`: `exact` vs `wht6` **3/3 exact match**, `c1=193.2` / `212.3`, `c8=967.6` / `937.4`, `pp8k=5,458.8 tok/s`, tool calls PASS, `13,859`-token needle PASS).
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `239/239` targets, `35/35` host unit and ABI 50 claim tests (`89/89` Python tool tests), `11/11` isolated per-plugin `Release` builds PASS, `rad-schemas` `390` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,453` chained kernels (`1,363` keep `s_dcache_inv`, `90` skip, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `1,880` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,712`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py`, `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 binary ISA audit (`radisa` with `libLLVM.so`) across all `6` packaged `gfx1201` kernel libraries:** `37` unique `gfx1201` objects, `3,062/3,062` kernels decoded (`100.0%`, `58,954,236` bytes), `0` ISA errors.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** bind-mount and `Dockerfile.overlay` checks PASS under default uid and `--user 1000:1000` (`14` OOT plugins active, stock retained, `390` shared ops / `0` disagree, `radiance --help` OK).

### Contributors
- [@aex90832](https://codeberg.org/aex90832): Reported and provided reproduction details for the `libr4d_hy4flash` `dsa_query` shadowing crash on `ernie55` (#244).
- [@keptn42](https://codeberg.org/keptn42): Fixed `libr4d_hy4flash` `dsa_query`/`dsa_pool` shadowing and multi-head flatten (PR #246, Closes #244), switched optional DFlash2 and trunk fusion probes to `RAD_OP_OPT` (PR #248), wired ABI 50 `ckpt_snap_ok` recurrent checkpoints across `qwen35_ktq`/`bailing_ktq`/`nemotronh_ktq` (PR #247, Ref #97), added `hyv4flash` `--weight-prefetch` support (PR #249, Closes #101), expanded CI/release automation (PR #243, Closes #242), ran live RDNA 4 promotion gates (#23, #37, #38, #40), and verified the `ktq-2.9.0-r0.6.7` release.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.9.0-r0.6.6...ktq-2.9.0-r0.6.7

## ktq-2.9.0-r0.6.6 (2026-12-10)

> **Upgrade note (Radiance `v2.9.0` / Plugin ABI 50):** Targets unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50) with `radiance-ktq-ktq-2.9.0-r0.6.6-linux-x86_64-gfx1201.tar.gz` tarballs (`14` OOT plugins).

### Breaking
- **Radiance `v2.9.0` (Plugin ABI 50) compatibility port (PR #241, Closes #240):**
  - Updated CMake (`find_package(radiance 50 REQUIRED)`, `ktq_require_abi(50)`), `radiance-target.json`, Dockerfiles, `install.sh`, Forgejo CI, and helper scripts to target unmodified stock `stilldeadcode/radiance:2.9.0` (Plugin ABI 50).
  - Aligned `plugins/libr4d_hy4flash/r4d_rows.cpp` `kv_store` and `kv_store_streamed` parameter schemas with stock `v2.9.0` (`rope_dim` optional int parameter; `rad-schemas` `390` shared ops / `0` disagree).
  - Removed redundant hardcoded `49u` ABI checks from the four `libr4d_*` host tests (all already assert `RAD_ABI_VERSION` directly) and added `v2.9.0` model config keys (`checkpoint-staging-slots`, `voice-dir`) to `tools/validate_ci_configs.py`.

### Added
- **Dedicated `CONTRIBUTORS.md` and enforced per-contributor release credits (PR #236):**
  - Added `CONTRIBUTORS.md` listing maintainers, code/review contributors, bug reporters, and upstream foundations, packaged it in `tools/package_release.sh`, and updated `tools/release_notes_draft.py` and `tools/validate_ci_configs.py` to enforce per-contributor summaries and `CONTRIBUTORS.md` / `Full Changelog` links in every release.
- **Automated upstream release tracking, target ABI sync, and release gate tooling (PR #237):**
  - Added `radiance-target.json` as single source of truth, `tools/bump_radiance_version.py` (`--version`/`--abi` and CI `--check`), generic `ktq_require_abi()` in `cmake/KtqOotHelpers.cmake`, `tools/upstream_watch.py` (`check`/`report`/`sync`), scheduled `.forgejo/workflows/upstream-watch.yml`, and portable `tools/auto_release_gate.sh` (using `docker export | tar` for minimal distroless stock images).

### Verified
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.9.0` SDK (Plugin ABI 50, `gfx1201`):**
  - `239/239` targets, `35/35` host unit and ABI 50 claim tests (`81/81` Python tool tests), `11/11` isolated per-plugin `Release` builds PASS, `rad-schemas` `390` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,453` chained kernels (`1,363` keep `s_dcache_inv`, `90` skip, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `1,880` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,712`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py` (`10` examples, `3` workflows, `21` recipes, `CHANGELOG.md`, `CONTRIBUTORS.md`), `tools/bump_radiance_version.py --check`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 binary ISA audit (`radisa` with `libLLVM.so`) across all `6` packaged `gfx1201` kernel libraries:** `37` unique `gfx1201` objects, `3,062/3,062` kernels decoded (`100.0%`, `58,954,236` bytes), `0` ISA errors.
- **Docker smoke (`tools/smoke_docker_oot.sh --tarball` on unmodified `stilldeadcode/radiance:2.9.0`):** bind-mount and `Dockerfile.overlay` checks PASS under default uid and `--user 1000:1000` (`14` OOT plugins active, stock retained, `390` shared ops / `0` disagree, `radiance --help` OK).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.9.0` (Plugin ABI 50) port, `libr4d_hy4flash` `kv_store` `rope_dim` schema alignment, and ABI-agnostic host test cleanup (PR #241, Closes #240), `CONTRIBUTORS.md` and enforced per-contributor release credits (PR #236), upstream release watcher, `radiance-target.json` ABI sync, and `auto_release_gate.sh` (PR #237), and full `v2.9.0` release verification.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.8.0-r0.6.5...ktq-2.9.0-r0.6.6

## ktq-2.8.0-r0.6.5 (2026-12-10)

> **Upgrade note (Radiance `v2.8.0` / Plugin ABI 49):** Targets unmodified stock `stilldeadcode/radiance:2.8.0` (Plugin ABI 49) with `radiance-ktq-ktq-2.8.0-r0.6.5-linux-x86_64-gfx1201.tar.gz` tarballs (`14` OOT plugins).

### Added
- **4-bit per-group affine PLE n-gram table support in `qwen4_ktq` (PR #234):**
  - Added `embed_lookup_planes` support in `plugins/qwen4_ktq/rad_block_ple.h` for per-group affine PLE encodings (`u4`/`i4`/`u8`/`i8` codes + per-group scale + optional LUT, e.g. `w4nl` `group=32` `scale=bf16`), keeping existing BF16 and global FP8 E4M3 PLE containers unchanged.
  - Cuts `Qwen4-35B-A3B` PLE n-gram table size from `19.07 GiB` (FP8 E4M3) to `10.73 GiB` (`-8.34 GiB` pinned host RAM and `.rad` disk size for 32 GB RAM hosts).
  - Live RDNA 4 verified on `stilldeadcode/radiance:2.8.0` (`eval160_v2` `KL mean = 0.02252`, `Top-1 = 94.47%`; `wikitext-2-raw-v1` `KL mean = 0.04245`, `Top-1 = 91.72%`; 1x R9700 262K serving smoke) with host unit test coverage (`qwen4exp_ple_4bit_planes_declare_and_step`).
- **Phase 1 CPU CI expansion (PR #233, Closes #223):**
  - Enabled `lint_repo.py --privacy`, `CHANGELOG.md` structure/duplicate validation (`validate_ci_configs.py`), and `release_notes_draft.py` dry-run ASCII checks in `.forgejo/workflows/ci.yml`.
  - Expanded `host-build` to a GCC + Clang dual-compiler matrix (`31` host CTests per compiler) with `ccache`, test-only host `*_schema_probe` modules diffed against stock Radiance `v2.8.0` `libref.so` via `rad-schemas` (`0 disagree`), and 11 isolated `HIP=OFF` per-plugin builds.

### Verified
- **Live R9700 (`stilldeadcode/radiance:2.8.0`, `230 W`) milestone gates closed:**
  - `#89` (`Qwen4-35B-A3B` `m594` + rotated `i8` `fwht128` DFlash2, `num-speculative-tokens: 7`): clean `TP4` startup across all 4 ranks (`10.68 GiB/card`, `0` `DenseQ::span` errors), `287.2 tok/s` aggregate greedy decode (peak `397.3 tok/s`), exact next-token parity across `TP1`/`TP2`/`TP4` (`2K/8K/16K/32K/64K`).
  - `#152` (`KTQI_MOE_H_A8=1` vs `0` on Qwen4 `m594` TP2): 100% exact SHA-256 greedy parity across decode, speculative verify, and `2K`/`8K`/`32K` prefill; steady speed flat (`-1.2%` to `+0.6%`, remains opt-in default `0`).
  - `#171` (Protected BF16 outlier experts in `MoeQKTQ`): TP1 + TP2 live RDNA 4 smoke and 1-variable KLD A/B verified (`m650-i8a8h` and `m325`, `eval160_v2` and `wikitext-2-raw-v1`, 38 protected BF16 experts).
  - `#222` (Standardized power-of-two `Qwen4-35B-A3B` prefill ladder + `--profile-ops` on `v2.8.0`): `TP2` `12,310.6` (`2K`), `12,407.2` (`16K`), `12,244.6` (`32K`), `12,073.7` (`64K`), `11,824.6 tok/s` (`128K`); `TP4` `10,982.4` (`2K`) to `10,453.0 tok/s` (`64K`).
- **Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.8.0` SDK (Plugin ABI 49, `gfx1201`):**
  - `239/239` targets, `35/35` host unit and ABI 49 claim tests (`77/77` Python tool tests), `11/11` isolated per-plugin `Release` builds PASS, `rad-schemas` `381` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,453` chained kernels (`1,363` keep `s_dcache_inv`, `90` skip, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `1,880` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,712`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls), `tools/validate_ci_configs.py` (`10` examples, `2` workflows, `21` recipes, `CHANGELOG.md`), and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- **RDNA 4 binary ISA audit (`radisa` with `libLLVM.so`) across all `6` packaged `gfx1201` kernel libraries:** `37` unique `gfx1201` objects, `3,062/3,062` kernels decoded (`100.0%`, `58,954,236` bytes), `0` ISA errors.

### Contributors
- [@keptn42](https://codeberg.org/keptn42): 4-bit per-group affine PLE n-gram table support in `qwen4_ktq` (`embed_lookup_planes`, PR #234), Phase 1 CPU CI expansion (privacy lint, GCC + Clang dual-compiler host matrix, `rad-schemas` diff, and 11 isolated `HIP=OFF` builds with `ccache`, PR #233 / Closes #223), live R9700 milestone gates (#89, #152, #171, #222), and release verification.

Full contributors list: [CONTRIBUTORS.md](CONTRIBUTORS.md)
Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.8.0-r0.6.4...ktq-2.8.0-r0.6.5

## ktq-2.8.0-r0.6.4 (2026-12-09)

> **Upgrade note (Radiance `v2.8.0` / Plugin ABI 49):** Targets unmodified stock `stilldeadcode/radiance:2.8.0` (Plugin ABI 49) with `radiance-ktq-ktq-2.8.0-r0.6.4-linux-x86_64-gfx1201.tar.gz` tarballs (`14` OOT plugins, including new `kernels/libr4d_qwen4_prefill.so`).

### Added
- **`libr4d_qwen4_prefill.so` zero-LDS RDNA 4 sparse QSA prefill plugin (PR #226):**
  - Added standalone RDNA 4 (`gfx1201`) kernel plugin `plugins/libr4d_qwen4_prefill` implementing zero-LDS `BQ=2` (`gqa=8`, TP1/TP2) and `BQ=4` (`gqa=4`, TP4) sparse QSA `attn_paged_gate_had_quant` with symmetric lockstep block-table merge, `global_load_tr_b128` transposed int8 V loads, and fused sigmoid gate + FWHT128 + int8 quant epilogue (`0` VGPR/SGPR spills, `0` private scratch, `0` waterfalls).
  - Delivered `2.06x` kernel speedup and `+6.0%..+7.6%` end-to-end Qwen4-35B-A3B prefill speedup across TP1, TP2, and TP4.
- **`ktqi` 4-class `_mod4` ETP MoE ops and `KTQI_MOE_IFACE_VERSION = 7` (PR #228, rebased from PR #217):**
  - Added 4-class `_mod4` expert-tensor-parallel MoE ops (`moe_ktq_gate_up_mod4`, `moe_ktq_up_mod4`, `moe_ktq_down_mod4`), zero-spill kernarg `planes_of`, `RateFrac` JOIN 3-load path, and `gfx1201` perf improvements (scoped to `hidden >= 2560` to prevent Qwen 4 / Hy4 decode regressions).
- **Protected BF16 outlier experts in `MoeQKTQ` (PR #172, Ref #171):**
  - Added opt-in support for keeping protected BF16 outlier experts alongside KTQ routed experts in `common/ktq_arch/rad_block_moe_q_ktq.h` (experimental engine feature).
- **`qwen4_ktq` `--prefill-span` and TP1 `moe_ktq_down_gather` (PRs #224, #227):**
  - Added `--prefill-span` and `--prefill-span-pass step` support in `qwen4_ktq.cpp`.
  - Added TP1-gated deterministic int32 `moe_ktq_down_gather` in `ktqi` and `qwen4_ktq`, eliminating the standalone `moe_gather` launch on TP1 prefill.
- **4-tier model classification (`README.md`, `CONTRIBUTING.md`):**
  - Replaced the previous Stable / Beta / Early Preview split with a 4-tier model classification (Tier 1 First Citizen, Tier 2 Second Lane, Tier 3 Good Support, Tier 4 WIP Incubator) and separated Maintenance/Legacy (`qwen35moe`), Experimental Engine Features (`PP2xTP2`, Protected BF16 Experts, `KTQI_MOE_H_A8=1`), and Out of Scope standalone embedders/rerankers.

### Performance
- **`ktqi` MoE prefill I8 fusion and scratch tightening (PRs #224, #227):**
  - Tightened `W_moe > 512` `AUTO` MoE scratch sizing and fused `gate_up` prefill activation preparation across both wave-per-row (`nrows >= 8`) and flat (`nrows < 8`) dispatch paths (`sizeof(KtqiMoe) == 512 B`, max HSA kernarg `768 B <= 768 B`).
- **`ktqi` `KTQI_MOE_H_A8=1` extended to `AUTO`/`dot_run` (PR #153, Ref #152):**
  - Extended benchmark-only `KTQI_MOE_H_A8=1` (default `0`) from `I8`-only to `AUTO`/`dot_run` with bit-exact `W1024` coverage in `test_moe` (`14/14` bit-exact checks; `M=1` `down` `-12.2%..-19.8%`, pair `-3.8%..-5.8%`; Qwen 4 `M=256` `down` `-3.6%..-5.7%`, pair `-0.8%..-1.3%`).

### Fixed
- **Radiance `v2.8.0` (Plugin ABI 49) compatibility port and mirrored upstream bugfixes (PR #231):**
  - Vendored 3 headers moved out of `<arch/...>` in Radiance `v2.8.0` (`plugins/gemma4_ktq/rad_block_gemma4_unified.h`, `plugins/qwen4_ktq/rad_block_ple.h`, `plugins/qwen4_ktq/rad_qsa.h`).
  - Mirrored `v2.8.0` bugfixes across OOT plugins: `libr4d_qwen4moe/r4d_qsa_score_h16_bf16.hip` (`cu[0] > 0` mixed-step clobber guard), `gemma4_ktq.cpp` (`rad_op_declared("attn_paged_*_ahead")` and `rad_step_fail`), `hyv4flash.cpp` (`cvec` `j_end` `!proj.steered()` guard), `rad_block_moe_q_ktq.h` (parity count guards), and `rad_block_dflash2_ktq.h` (`ctx->weight_prefetch_off`).
- **`ktqi` AQL `768 B` kernarg compliance (PR #228):**
  - Split `Ktqr4dDenseGemm` (`cls[1]`) so all compiled `gfx1201` kernels fit within the `768 B` AQL kernarg limit.
- **`ktqi_gpu_test` `ktqi_moe_down_gather` chain expectation (PR #153):**
  - Updated `plugins/ktqi/tests/ktqi_gpu_test.hip` to expect chain level `0` on prefill-only `ktqi_moe_down_gather`.

### Verified
- Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.8.0` SDK (Plugin ABI 49, `gfx1201`): `221/221` targets, `35/35` host unit and ABI 49 claim tests (including `76/76` Python tool tests), `11/11` isolated per-plugin `Release` builds PASS, `14/14` OOT + `58` stock plugins active via `rad-info --plugins` in unmodified `stilldeadcode/radiance:2.8.0`, `rad-schemas` `381` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,453` chained kernels (`1,363` keep `s_dcache_inv`, `90` skip it, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch --check-waterfall` `1,880` kernels across all `5` pure OOT kernel plugins (`ktqi.so` `1,712`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`, `libr4d_bailing.so` `7`, `libr4d_qwen4_prefill.so` `5`; `0` spills, `0` private scratch, `0` waterfalls), max HSA kernarg size `768 B <= 768 B` across `3,808` compiled kernels, `tools/validate_ci_configs.py` (`10` examples, `2` workflows, `21` recipes), and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- RDNA 4 binary ISA audit (`radisa` with `libLLVM.so`) across all `6` packaged `gfx1201` kernel libraries (`ktqi.so`, `libr4d_bailing.so`, `libr4d_qwen4_prefill.so`, `libr4d_qwen4moe.so`, `libr4d_ricursive.so`, `libr4d_hy4flash.so`): `37` unique `gfx1201` objects, `3,062/3,062` kernels fully decoded (`100.0%`, `58,954,236` bytes), `0` ISA errors.
- Packaging and offline Docker smoke (`tools/package_release.sh` + `tools/smoke_docker_oot.sh --tarball`) against unmodified `stilldeadcode/radiance:2.8.0`: `radiance-ktq-ktq-2.8.0-r0.6.4-linux-x86_64-gfx1201.tar.gz` (`50 MiB`, `sha256sum -c` OK), bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `14` OOT plugins active, stock retained, `381` shared / `0` schema disagreements, `radiance --help` OK).
- Live R9700 (`gfx1201`) GPU verification on combined `v2.8.0` `main`:
  - `ktqi_gpu_test`: PASS (`64` rates, `128` GEMMs, `48` shapes, T2, TP slices, `18` refusals, `108/108` chain parity).
  - `test_moe` multi-mode: PASS (`14/14` `h_a8` bit-exact checks including `W1024` `AUTO`/`dot_run`, `7/7` `down_gather` cases, `20` I8 prefill checks, `64` rate sweeps across `auto`/`dot`/`i8`).
  - `libr4d_qwen4_prefill` (`BQ=2` `gqa=8` + `BQ=4` `gqa=4`): `2.06x` kernel speedup and `+6.0%..+7.6%` end-to-end Qwen4-35B-A3B prefill speedup across TP1, TP2, and TP4 (`0` spills, `0` scratch, `0` waterfalls).

### Contributors
- [@Nunze](https://codeberg.org/Nunze): `ktqi` 4-class `_mod4` ETP MoE ops, zero-spill kernarg `planes_of`, `RateFrac` JOIN 3-load path, and `gfx1201` perf improvements (PR #217 / #228, original authorship preserved).
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.8.0` port and mirrored bugfixes (PR #231), `libr4d_qwen4_prefill` zero-LDS `BQ=2`/`BQ=4` sparse QSA prefill plugin (PR #226), `qwen4_ktq` `--prefill-span` and TP1 `moe_ktq_down_gather` + fused `gate_up` I8 prep (PRs #224, #227), protected BF16 outlier experts (PR #172), `KTQI_MOE_H_A8=1` `AUTO`/`dot_run` extension and `ktqi_gpu_test` fix (PR #153), `Ktqr4dDenseGemm` `768 B` kernarg split and `hidden >= 2560` scoping (PR #228), 4-tier model policy, and release verification.

Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.7.0-r0.6.3...ktq-2.8.0-r0.6.4

## ktq-2.7.0-r0.6.3 (2026-12-08)

> **Upgrade note (Radiance `v2.7.0` / Plugin ABI 49):** Targets unmodified stock `stilldeadcode/radiance:2.7.0` (Plugin ABI 49) with `radiance-ktq-ktq-2.7.0-r0.6.3-linux-x86_64-gfx1201.tar.gz` tarballs (`13` OOT plugins, including new `kernels/libr4d_bailing.so`).

### Breaking
- **Radiance `v2.7.0` (Plugin ABI 49) port and `libr4d_qwen4moe` delta cleanup (PRs #219, #220):**
  - Upgraded CMake (`find_package(radiance 49 REQUIRED)`, `ktq_require_abi49()`), standalone `libr4d_*` builds, ABI claim/host tests, Forgejo CI, Dockerfiles, and helper script defaults to target unmodified stock Radiance `v2.7.0` (Plugin ABI 49).
  - Adapted `common/ktq_arch/rad_block_moe_q_ktq.h` to ABI 49's 5-argument `CalibExperts::write`, simplified `plugins/qwen4_ktq/rad_qsa_ktq.h` to delegate `qsa_work_bkey_tail` to stock `v2.7.0` `QsaIndexer::op_wpt`, and aligned `libr4d_hy4flash` `mla_project_kv` operand names (`rad-schemas`: `381` shared ops, `0` disagree).
  - Pruned `libr4d_qwen4moe.so` (`0.4.0`, PR #220, `-1,530` lines) to a 100% pure OOT delta (`5` schemas, `7` kernel rows, `0` stock overrides), removing the DFlash2 fused conv, `qsa_work_bkey_tail`, and standalone `hc_write`/`hc_read`/`hc_write_read` duplicates now natively merged into stock `v2.7.0` `libr4d.so`.

### Added
- **`libr4d_bailing.so` RDNA 4 BF16 WMMA MLA prefill expansion plugin (PR #208, Closes #206):**
  - Added standalone RDNA 4 (`gfx1201`) kernel plugin `plugins/libr4d_bailing` implementing BF16 WMMA `mla_expand_paged` and `mla_expand_rows` (`0` VGPR/SGPR spills, `0` private scratch, level-2 ABI chaining), lifting Ling-3.0-flash-Sante long-context prefill by up to `2.38x` at `116k` context (`848 -> 2,021 tok/s`, `144.47s -> 60.59s`).
- **`qwen4_ktq` Radiance MTP parity (PR #211, Closes #200):**
  - Ported 2-bit `DraftHeadQ2`, coupled draft walk (`--draft-coupling on`), and `i8a8h` `blk.40` parity for Qwen 4 native MTP.
- **PR label CI gate (PR #197):** Added `.forgejo/workflows/pr-labels.yml` requiring at least one type label on pull requests.

### Performance
- **`ktqi` and `qwen35_ktq` Pass 6: TP2+ head split, FV-A3, and decode-band AQ (PR #166, Closes #165):**
  - Split the replicated R16 `lm_head` over ranks at TP2+ (`exact`), added FV-A3 last-layer prefill elision for `qwen35_ktq` dense (`8k x1.018` / `32k x1.023` TP1, `8k x1.011` / `32k x1.019` TP2), tuned the decode-band RMSNorm AQ site to one wave per `(block, plane)`, and extended `test_aq --bench` to decode-band and 2048-row GB/s timings.
- **`ktqi` and `gemma4_ktq` RDNA 4 optimizations and AQ v10 sandwich norm fusion (PRs #212, #213, #214, #215; Closes #198, #199, #201, #202):**
  - Bumped `KTQI_IFACE_VERSION = 10` and fused Gemma 4's post-attention/FFN sandwich norm and `layer_scalar` directly into `ktqi_actq`, unlocking `aq_gu`, `mad_gemv`, and `psplit`.
  - Dropped redundant KTQ prefetches, fused `wht6`/TP4 junctions and layer 59 tail, enabled `h512` chaining, added FV-A3 last-layer prefill elision and `int8_verify` wiring, and fused Assistant Head junctions.
- **`bailing_ktq` and `ktqi` 512-expert MoE prefill optimizations (PRs #209, #218; Closes #205, #207):**
  - Fixed `a8g128` + `ar_rmsnorm` coexistence, enabled `int8_verify`, L0-L1 ARN, shared-expert AQ, and KDA prefetch, and updated Ling TP2 serving docs/recipes.
  - Restricted `moe_auto_pick()`'s `T <= KTQI_MOE_DOT_ROWS * n_expert` decode-density guard to `!is_prefill`, routing 512-expert MoE prefill `M = 65..128` directly to `KTQI_MOE_MODE_I8` (`M = 96` `-28.1%`..`-33.2%`, `M = 128` `-28.5%`..`-33.4%` with `M <= 64` decode and 128/256-expert models unchanged).
- **`ricursive_ktq` and `libr4d_ricursive` wave-2 optimizations (PRs #196, #210; Closes #187, #204):**
  - Consolidated DFlash2 into the shared header with MXFP4 conv/actq fusions and BF16 rerank, fixed the SWA interior fast path, raised `libr4d_ricursive` chain cap to `64`, enabled `int8_verify`, clamped weight prefetch, raised `ktqi` A8 chunk cap to `208 MiB`, and added fused `swiglu_clamped` pre-op to `ktqi_actq`.

### Fixed
- **`bailing_ktq` MTP `op_prev` capacity (PR #219):** Declared `BailingMtpKtq::op_prev` `gather_rows` up to `g.max_tok` instead of `head_max`, fixing an abort on prompts longer than `head_max` (`32` tokens) with MTP enabled, with serving-geometry regression coverage.
- **`gemma4_ktq` head edge cases (PR #213, Closes #202):** Honored `draft_head_off` and guarded `T <= 0`.
- **`ricursive_ktq`, `libr4d_ricursive`, and tooling hardening (PRs #193, #194, #195; Closes #186, #188, #189, #190, #191, #192):** Honored `draft_head_off`, allowed `draft_coupling` to override `draft_tree`, preserved NaNs in `r4d_f2bf`, fixed `valres_lerp` aliasing, `rank >= 3` contiguity, `attn` `max_blocks` divide-by-zero, KFD parsing, GCC host warnings, and Ricursive recipe stems/audit scripts.

### Verified
- Full `-DCMAKE_BUILD_TYPE=Release` verification against unmodified stock Radiance `v2.7.0` SDK (Plugin ABI 49, `gfx1201`): `209/209` targets, `33/33` host unit and ABI 49 claim tests (including `76/76` Python tool tests), `10/10` isolated per-plugin `Release` builds PASS, `13/13` OOT + `57` stock plugins active via `rad-info --plugins` in unmodified `stilldeadcode/radiance:2.7.0`, `rad-schemas` `381` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,377` chained kernels (`1,287` keep `s_dcache_inv`, `90` skip it, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch` `1,698` kernels across all 4 pure OOT kernel plugins (`ktqi.so` `1,535`, `libr4d_bailing.so` `7`, `libr4d_qwen4moe.so` `120`, `libr4d_ricursive.so` `36`; `0` spills, `0` private scratch), `tools/validate_ci_configs.py`, and `tools/lint_repo.py` (`0` errors) PASS.
- RDNA 4 binary ISA audit (`radisa` `run.sh`) across all `5` compiled `gfx1201` kernel libraries (`ktqi.so`, `libr4d_bailing.so`, `libr4d_qwen4moe.so`, `libr4d_ricursive.so`, `libr4d_hy4flash.so`): `45` unique `gfx1201` objects, `3,005/3,005` kernels fully decoded (`100.0%`, `56,045,556` bytes), `0` ISA errors.
- Live R9700 (`gfx1201`) GPU CTests (`ctest -L gpu`): `13/13` PASS (`370.44 s`, including `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_moe`, `embed_ktqi_gpu_test`, `libr4d_bailing_gpu_test`, `libr4d_hy4flash_gpu_test`, `libr4d_ricursive_gpu_test`, `libr4d_qwen4moe_gpu_test`) plus explicit `test_aq` `429/429` checks PASS (`0` failures across dense, `psplit`, `swiglu_clamped`, and Gemma 4 sandwich norm).
- Packaging and offline Docker smoke (`tools/package_release.sh` + `tools/smoke_docker_oot.sh --tarball`) against unmodified `stilldeadcode/radiance:2.7.0`: `radiance-ktq-ktq-2.7.0-r0.6.3-linux-x86_64-gfx1201.tar.gz` (`48 MiB`, `sha256sum -c` OK), bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `13` OOT plugins active, stock retained, `381` shared / `0` schema disagreements, `radiance --help` OK).
- Live 2x R9700 (`230 W` cap, TP2 `exact`, `bf16` KV) serving and KLD on unmodified `stilldeadcode/radiance:2.7.0`:
  - **Ling-3.0-flash-Sante `m350` (`54.73 GiB`, MTP-3 + `draft-coupling: on`, `max-model-len: 131072`, `libr4d_bailing` + `a8g128`):** `c=1` `202.5 tok/s`, `c=4` `459.8 tok/s`, `c=8` `706.7 tok/s` (`+6.8%`), `pp2k` `4,592 -> 5,655 tok/s` (`+23.2%`), `pp8k` `3,972 -> 5,589 tok/s` (`+40.7%`), `pp16k` `3,183 -> 5,042 tok/s` (`+58.4%`), `pp32k` `2,253 -> 4,115 tok/s` (`+82.6%`), `pp64k` `1,349 -> 2,907 tok/s` (`+115.6%` / `2.16x`), `pp116k` (`122,451` tok) `848 -> 2,021 tok/s` (`+138.4%` / `2.38x`); full-vocab `wikitext-2` KLD (`25,500` positions vs HF BF16/FP32 ref, `ref_ppl=3.9168`): mean `0.02875` (`max 1.362`, `top-1 93.51%`, `ppl 4.0168`) vs `0.02908` without `a8g128`.
  - **Ling 3.1 Air VL `K4.0` (`60.5 GiB`, `host-pool-mib: 16384`, 3-run mirrored A/B, `6/6` bit-exact):** `c=1` `126.1 -> 133.1 tok/s` (`+5.6%`), `c=4` `326.9 -> 347.7 tok/s` (`+6.4%`), `c=8` `477.7 -> 494.7 tok/s` (`+3.5%`), `pp2k` `4,577 -> 5,793 tok/s` (`+26.6%`), `pp8k` `4,370 -> 6,136 tok/s` (`+40.4%`), `pp24k` `2,647 -> 5,622 tok/s` (`+112.4%` / `2.12x`).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): `ktqi` and `qwen35_ktq` Pass 6 optimizations (PR #166, 10 commits: TP2+ replicated R16 `lm_head` split, FV-A3 last-layer prefill elision, decode-band RMSNorm AQ producer optimization, and `test_aq --bench` decode-band + 2048-row GB/s benchmark).
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.7.0` (ABI 49) port and `libr4d_qwen4moe` pure-delta cleanup (PRs #219, #220), `libr4d_bailing` BF16 WMMA MLA prefill plugin and `bailing_ktq`/`ktqi` 512-expert MoE prefill + MTP fixes (PRs #208, #209, #218, #219), Gemma 4 AQ v10 sandwich norm fusion and optimizations (PRs #212, #213, #214, #215), Ricursive / `libr4d_ricursive` hardening and wave-2 optimizations (PRs #193, #194, #195, #196, #210), Qwen 4 MTP parity (PR #211), PR label CI gate (PR #197), and release verification.

Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.6.0-r0.6.2...ktq-2.7.0-r0.6.3

## ktq-2.6.0-r0.6.2 (2026-12-07)

> **Patch release note (Radiance `v2.6.0` / Plugin ABI 48):** Targets unmodified stock `stilldeadcode/radiance:2.6.0` (Plugin ABI 48) with `radiance-ktq-ktq-2.6.0-r0.6.2-linux-x86_64-gfx1201.tar.gz` tarballs.

### Performance
- **`ktqi` RDNA 4 MoE decode and prefill optimizations (PR #167):**
  - Fused `rotate128` directly into `ktqi` decode `moe_pass` via double-buffered XOR-swizzled bank-conflict-free LDS with next-K-block `x`/`suh` prefetch and idle-wave guards, eliminating the `gate_up`/`down` `moe_prep` round-trip at sparse decode widths.
  - Reduced decode `gate_up` LDS footprint to `16 KiB` and raised decode `gate_up`, `down`, and `up` occupancy to `8` waves/SIMD on `gfx1201`.
  - Routed sparse MoE decode (`T <= 2 * n_expert`, `W_moe <= 512`) in `moe_auto_pick()` to F16 WMMA with deterministic K-split and 3-stage prefetch, cutting Qwen 4 TP2 `test_moe --bench --cold 16` pair latency by `23.0-30.5%` at `M=1` and `14.4-22.4%` at `M=8` across `K4.5..K6.5`.
  - Eliminated `ds_bpermute` shuffles in `moe_i8_pass` and its epilogue, and reduced bit-exact trellis word loads across `K=5` and fractional `RateFrac` `MODE=2` rates.

### Added
- **CI `host-build`, register-spill auditor, and expanded repo/config checks (PRs #170, #173, #174; Closes #131):**
  - Added the `host-build` Codeberg Actions CI job (`-DKTQ_BUILD_HIP=OFF`, `ctest -L host -j$(nproc)`) against the Radiance `v2.6.0` ABI 48 header-only SDK.
  - Added `tools/spill_audit_oot.py` (separating VGPR/SGPR register spills `--check` from fixed private scratch `--check-scratch` and optional `v_cmpx_eq_u64` waterfall checks), wired into `tools/verify_oot.sh` Step `5d` (`0` spills and `0` scratch across pure OOT kernel plugins).
  - Expanded `tools/lint_repo.py` (`git ls-files`, Markdown heading anchors, reference links, source ASCII hygiene, `--privacy`, `--legacy-names`, read-only-safe `py_compile`) and `tools/validate_ci_configs.py` (`server.kernels` delta-first order and placeholder `model:` checks), with unit tests in `tools/tests/test_lint_and_audits.py`.
- **Onboarding, security, and contributor docs (PRs #161, #162, #163, #164, #169; Closes #134):**
  - Added `SECURITY.md`, `docs/ENVIRONMENT.md`, `docs/GLOSSARY.md`, and `plugins/ktqquant/recipes/README.md` (documenting all 21 checked-in recipes).
  - Split Gemma 4 serving configs into `examples/gemma4-31b-tp2.yaml` and `examples/gemma4-26b-a4b-tp2.yaml`, aligned example model IDs to `-ktq`, updated `docs/BUILD.md` prerequisites for Radiance `v2.6.0` ABI 48, and documented maintainer self-service workflow and the zero-open-issues milestone release gate in `CONTRIBUTING.md`.

### Fixed
- **`ktqi` KFD load-guard hardening, MoE env caching, and dead-file cleanup (PR #175, Closes #133):**
  - Removed unused `cmake/RadSimdLevels.cmake` and orphaned `plugins/ktqi/tests/ktqi_twopass_frag.cpp`, and cleaned up dead `#ifndef KTQI_NO_LIBR4D` stubs in `ktqi_twopass_host_test.c`.
  - Parameterized `ktqi_check_kfd_topology(root)` in `plugins/ktqi/rows.c` with line-oriented `fgets` + `sscanf` and added `mkdtemp()` host unit tests covering missing KFD, CPU-only nodes, mixed GPUs, and non-gfx12-only GPUs.
  - Removed unused `m` from `moe_auto_pick()`, removed dead `ktqi_moe_rw_for`/`ktqi_moe_rw` wrappers, cached MoE environment flags in a single `KtqiMoeEnv` snapshot initialized at `rad_plugin_open()` (`ktqi_moe_env_reload()` for test harnesses) so scratch sizing and launch stay consistent, and formally marked `KTQI_MOE_H_A8` benchmark-only (default `0`).
- **Neutral GPU gate tooling defaults (PR #168, Closes #130):** Neutralized lock verbs (`status`, `acquire`, `release`), made `--lock-cmd` optional with single-host defaults (`--cards 0 --tp 1`, no forced CPU pinning), and documented single-host usage in `docs/BUILD.md`.

### Verified
- Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.6.0` SDK (Plugin ABI 48, `gfx1201`): `198/198` targets, `31/31` host unit and ABI 48 claim tests (including `67/67` Python tool tests), `9/9` isolated per-plugin `Release` builds PASS, `12/12` OOT plugins active via `rad-info --plugins` (overlay and standalone, stock retained), `rad-schemas` `338` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,390` chained kernels (`1,300` keep `s_dcache_inv`, `90` skip it, `0` scalar loads behind acquire), `spill_audit_oot.py --check --check-scratch` `1,717` kernels across pure OOT kernel plugins (`ktqi.so` `1,531`, `libr4d_qwen4moe.so` `168`, `libr4d_ricursive.so` `18`; `0` spills, `0` private scratch), `libr4d/isa/res.sh` on `plugins/ktqi` (`1,746` kernels, `max_spill=0`, `max_scratch=0`), `tools/ktq_recipe_check.py`, and `tools/lint_repo.py --privacy` (`0` errors) PASS.
- RDNA 4 binary ISA audit (`radisa` `run.sh`) across all `gfx1201` kernel libraries (`ktqi.so`, `libr4d_qwen4moe.so`, `libr4d_hy4flash.so`, `libr4d_ricursive.so`): `36` unique `gfx1201` objects, `2,899/2,899` kernels fully decoded (`100.0%`, `55,400,944` bytes), `0` ISA errors.
- Live R9700 (`gfx1201`) GPU CTests (`ctest -L gpu`): `12/12` PASS (`371.83 s`, including `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_moe`, `embed_ktqi_gpu_test`, `libr4d_hy4flash_gpu_test`, `libr4d_ricursive_gpu_test`, `libr4d_qwen4moe_gpu_test`).
- Live 2x R9700 (TP2 P2P, `i8` KV, `ngram-placement: ram`) serving A/B and smoke on unmodified `stilldeadcode/radiance:2.6.0`:
  - **Qwen4-35B-A3B `ktq-v1` `m594` + DFlash2 (`r0.6.1` vs `r0.6.2`, `d=7` adaptive):** `c=1` decode median `212.50 -> 220.68 tok/s` (`+3.85%`), `c=4` aggregate decode `559.84 -> 670.24 tok/s` (`+19.72%`), `c=8` aggregate decode `841.31 -> 901.26 tok/s` (`+7.13%`), `pp8k` (`8,291` tok) prefill `11,058.2 -> 11,156.7 tok/s` (`+0.89%`); final `main` smoke PASS (`216.69 tok/s`).

### Contributors
- [@rkcth](https://codeberg.org/rkcth): `ktqi` RDNA 4 MoE decode and prefill optimizations (PR #167, 10 commits: fused decode `rotate128` via double-buffered XOR-swizzled LDS, 16 KiB LDS 8-waves/SIMD decode occupancy, sparse `W_moe <= 512` F16 WMMA + deterministic K-split, zero-`ds_bpermute` `moe_i8_pass`, and bit-exact trellis load reductions across `K=5` and fractional rates).
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.6.0` ABI 48 `host-build` CI job (PR #174), `spill_audit_oot.py` and expanded lint/config validation (PRs #170, #173), `ktqi` KFD load-guard hardening, MoE env caching, and dead-file cleanup (PR #175), neutral GPU gate defaults (PR #168), security/environment/glossary/recipe onboarding docs and Gemma 4 example split (PRs #161, #162, #163, #164, #169), and release verification.

Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.6.0-r0.6.1...ktq-2.6.0-r0.6.2

## ktq-2.6.0-r0.6.1 (2026-12-06)

> **Patch release note (Radiance `v2.6.0` / Plugin ABI 48):** Targets unmodified stock `stilldeadcode/radiance:2.6.0` (Plugin ABI 48) with `radiance-ktq-ktq-2.6.0-r0.6.1-linux-x86_64-gfx1201.tar.gz` tarballs.

### Changed
- **Per-model INT8 VERIFY selection via kernel options (PR #150, `KTQI_IFACE_VERSION` 8):** Switched `ktqi` INT8 VERIFY selection from environment variables (`KTQI_INT8_VERIFY` / `EXL3I_INT8_VERIFY`) to per-model kernel options so each architecture plugin selects its verified default (enabled by default for Qwen 4).

### Performance
- **`ktqi` and `qwen35_ktq` RDNA 4 kernel optimizations part 2 (PR #150):**
  - Double-buffered the MoE `int8` prefill tile and expanded `gate_up` to 4-tile units, with five-wave tuning for spilling four-tile INT8 VERIFY instances and plain weight loads on the MoE `int8` tile.
  - Added four-stage loads and zero-VGPR-spill byte-sum GEMV at sub-1 rates, three-load tiled fractional-K decode GEMV with load fences and plain weight loads where NT loses, and a six-block minimum per slice in decode K-split.
  - Fused `qwen35_ktq` TP2 dense trunk all-reduce directly into the following RMSNorm and removed redundant weight reads beside trunk and drafter collectives.
  - Extended `test_moe` and `bench_twopass` microbench filters (`--cold`, `--rate`, `--shapes`, `--tokens`, `--dims`, `--soff`) and R9700 benchmark notes.
- **Fast PR verification and `ccache` support (PR #151, Closes #147):** Added `--skip-isolated` / `SKIP_ISOLATED=1` and automatic `ccache` compiler-launcher detection to `tools/verify_oot.sh`, raised the auto-detected `JOBS` cap to `24`, documented NVMe + `TMPDIR=/dev/shm` + `ccache` in `docs/BUILD.md`, and added unit tests in `tools/tests/test_verify_oot.py`.

### Fixed
- **`gemma4_ktq` Radiance `v2.6.0` shape-probe compatibility (PR #155, Closes #154):** Disabled `out->shape_probe_ok` (`0`, matching stock `arch/gemma4` and `arch/gemma4_bf16`) in `plugins/gemma4_ktq/gemma4_ktq.cpp` so Gemma 4 31B EXL3 models load cleanly on `stilldeadcode/radiance:2.6.0` without `rad_arch_declare returned invalid argument` sizing failures.
- **`libr4d_qwen4moe` `hc_mix_ctr` null-stream lookup and 4-slot exhaustion (PR #158, Closes #157):** Published `ctr` with release-acquire ordering after storing `key`, checked `ctr != nullptr` before comparing `key == s` (fixing stream `0` falling back out of the WMMA tiled path), and expanded the per-device stream table from 4 to 64 slots so multi-stream callers and P2P tests never silently split ranks between tiled and untiled paths.
- **`qwen4_ktq` declared `b_hout` logits-input buffer contract (PR #160, Closes #159):** Removed the `tail_identity` decode/verify bypass in `plugins/qwen4_ktq/qwen4_ktq.cpp` so `m.op_gather` always populates `m.b_hout` before `m.op_logits` (matching stock `arch/qwen4exp_fp8`), keeping `prog_.logits_hidden_buf` live for Radiance core features (such as `--multilingual-guard`).
- **Documentation clarity (PR #149):** Defined KTQ (Knapsack Trellis Quant) in the `README.md` intro.

### Verified
- Full `-DCMAKE_BUILD_TYPE=Release` verification (`tools/verify_oot.sh`) against unmodified stock Radiance `v2.6.0` SDK (Plugin ABI 48, `gfx1201`): `198/198` targets, `31/31` host unit and ABI 48 claim tests (including `60/60` Python tool tests), `9/9` isolated per-plugin `Release` builds PASS, `12/12` OOT plugins active via `rad-info --plugins` (overlay and standalone, stock retained), `rad-schemas` `338` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,368` chained kernels (`1,278` keep `s_dcache_inv`, `90` skip it, `0` scalar loads behind acquire), `tools/ktq_recipe_check.py`, and `tools/lint_repo.py` (`0` errors) PASS.
- `tools/package_release.sh` + `tools/smoke_docker_oot.sh --tarball` against unmodified `stilldeadcode/radiance:2.6.0`: `radiance-ktq-ktq-2.6.0-r0.6.1-linux-x86_64-gfx1201.tar.gz` (`47 MiB`, `sha256sum -c` OK), bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `12` OOT plugins active, stock retained, `338` shared / `0` schema disagreements, `radiance --help` OK).
- RDNA 4 binary ISA audit (`radisa` `run.sh`) across all packaged `gfx1201` kernel libraries (`ktqi.so`, `libr4d_qwen4moe.so`, `libr4d_hy4flash.so`, `libr4d_ricursive.so`): `36` unique `gfx1201` objects, `2,855/2,855` kernels fully decoded (`100.0%`), `0` ISA errors.
- Live R9700 (`gfx1201`) GPU CTests (`ctest -L gpu`): `12/12` PASS (`ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `ktqi_moe`, `embed_ktqi_gpu_test`, `libr4d_hy4flash_gpu_test`, `libr4d_ricursive_gpu_test`, `libr4d_qwen4moe_gpu_test`).
- Live 2x R9700 (`230 W` cap, TP2 P2P, `i8` KV) serving regression checks on unmodified `stilldeadcode/radiance:2.6.0`:
  - **Gemma 4 31B EXL3-V3 K4.0 (PR #155):** Loads cleanly on TP2 with zero sizing errors (`c=1` `114.0 t/s`, `c=8` `373.4 t/s`).
  - **Qwen 3.8 27B Dense EXL3-V3 (`r0.6.0` vs `r0.6.1`, PR #150 TP2 AR->Norm fusion):** `c=1` median `135.4 -> 146.1 t/s` (`+7.9%`), `c=8` avg `477.3 -> 531.4 t/s` (`+11.3%`).
  - **Qwen4-35B-A3B `ktq-v1` `m594` + DFlash2 (`r0.6.0` vs `r0.6.1`):** `c=1` median `230.2 -> 231.9 t/s`, `c=8` avg `830.7 -> 814.4 t/s`; exact `eval160_v2` KLD (`bf16` KV, 246,639 positions vs `Qwen/Qwen4-35B-A3B` BF16): mean `0.118454` (vs `0.117477`), median `0.005762` (vs `0.005778`), p99 `2.6451` (vs `2.6851`), top-1 `92.212%` (vs `92.204%`), PPL ratio `x1.0051`.

### Contributors
- [@Hero422](https://codeberg.org/Hero422): `ktqi` and `qwen35_ktq` RDNA 4 kernel optimizations part 2 (PR #150, 31 commits: `KTQI_IFACE_VERSION` 8 per-model INT8 VERIFY, double-buffered 4-tile MoE `int8` prefill, fractional-K / sub-1 zero-spill GEMV, TP2 all-reduce norm fusion, and R9700 microbench tooling).
- [@keptn42](https://codeberg.org/keptn42): `gemma4_ktq` `shape_probe_ok` fix (PR #155), `libr4d_qwen4moe` `hc_mix_ctr` fix (PR #158), `qwen4_ktq` `b_hout` live buffer fix (PR #160), `verify_oot.sh` `--skip-isolated` + `ccache` fast verification mode (PR #151), KTQ intro docs (PR #149), and release verification.

Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/ktq-2.6.0-r0.6.0...ktq-2.6.0-r0.6.1

## ktq-2.6.0-r0.6.0 (2026-12-06)

> **Upgrade note (Radiance `v2.6.0` / Plugin ABI 48 and repository rename):** This release targets unmodified stock `stilldeadcode/radiance:2.6.0` (Plugin ABI 48) and is the first release under the renamed `keptn42/radiance-ktq` repository with `radiance-ktq-ktq-2.6.0-r0.6.0-linux-x86_64-gfx1201.tar.gz` tarballs and `kernels/ktqi.so`.
> **Dual-read compatibility window ([#71](https://codeberg.org/keptn42/radiance-ktq/issues/71)):** All existing published `EXL3-V3` (`ktq-v1`) `.rad` containers, legacy `exl3` / `exl3i` claims and quantizer names, and `EXL3I_*` environment aliases remain accepted through `r0.8.x` and are scheduled for removal in `r0.9.0`.

### Breaking
- **Radiance `v2.6.0` (Plugin ABI 48) upgrade (PR #143, Closes #142):**
  - Upgraded CMake (`find_package(radiance 48 REQUIRED)`, `ktq_require_abi48()`), `common/tests/arch_fakes.h` (ABI 48 builder/runtime fakes, `RAD_MTP_COUPLE_MAX_ROUNDS=15`, `RAD_OP_OPT`, `seen_bufs`), Dockerfiles, `install.sh`, `tools/`, and documentation to target stock Radiance `v2.6.0` (Plugin ABI 48).
  - Updated `plugins/ktqquant/recipes/qwen4-35b-a3b-ktq-hybrid-df2.recipe` so `*_hc_down.weight` and `*_hc_up.weight` stay in 100% BF16 (`cast dtype=bf16`).
  - Updated `examples/qwen4-35b-a3b-tp2.yaml` for full 1M context (`max-model-len: 1048576`, `max-num-batched-tokens: 4096`), `libr4d_qwen4moe` ahead of `libr4d`, `qwen4-35b-a3b-ktq` naming, and explicit DFlash2 options (`draft-window: adaptive`, `draft-verify: traversal`, `draft-depth0: on`, `draft-short-from: 4`).
- **KTQ migration and repository rename (`radiance-exl3-oot -> radiance-ktq`, PRs #66, #77, #80, #81, #82, #83, #145):**
  - Renamed kernel, quantizer, and architecture plugins (`exl3i.so -> ktqi.so`, `exl3quant.so -> ktqquant.so`, `*_exl3.so -> *_ktq.so`), ops (`exl3i_* -> ktqi_*`, `moe_exl3_* -> moe_ktq_*`), environment variables (`EXL3I_* -> KTQI_*`), release tags (`ktq-<radiance>-r<MAJOR>.<MINOR>.<PATCH>`), and tarball names (`radiance-ktq-<tag>-linux-x86_64-gfx1201.tar.gz`).
  - Consolidated Qwen 3.5 (`qwen35_ktq.so`) and Qwen 4 (`qwen4_ktq.so`) into ABI 48 multi-claim plugins (`12` total OOT plugins).

### Added
- **Qwen 4 hybrid `i8a8h` trunk + `ktq-v1` routed experts and ABI 47/48 capabilities (PRs #119, #120, #127):**
  - Added hybrid rotated int8 (`i8a8h`) dense trunk and unrotated int8 `output.weight` support alongside `ktq-v1` (`mad`) routed MoE experts (`plugins/ktqquant/recipes/qwen4-35b-a3b-ktq-hybrid-df2.recipe`), plus shared `KtqAq` activation quantization fusion across `GdnHcKTQ`, `AttnQsaKTQ`, and `MoeQKTQ` shared experts.
  - Enabled `state_f16_ok` (`--state-cache-dtype f16`), `kv_stream_ok` (`--kv-resident`) for QSA attention, DFlash2 `repl_layers` (`RADIANCE_DF2_REPL`, on by default at `world > 1` and `n_embd <= 2048`), QSA `SideOps` deferral, and `draft-coupling`.
- **Rotated KV cache and stable dense recipes (PRs #65, #68, #113):** Added rotated `i6r` and `i4r` KV cache support in `qwen35_ktq`, set `kv_block=4` and GQA validation in `qwen4_ktq`, and added stable dense recipes and serving examples for Gemma 4 and Qwen 3.5 / 3.8.
- **GPU gate, benchmarking, and release tooling (PRs #69, #70, #79, #84, #87, #88, #90):** Added `tools/gpu_gate_oot.sh`, `tools/bench_oot.py`, `tools/bench_compare.py`, `tools/release_oot.sh`, `tools/release_notes_draft.py`, stdlib YAML fallback in `tools/validate_ci_configs.py`, and GPU CTest suites for `libr4d_hy4flash`, `libr4d_qwen4moe`, and `ktqi` chain parity.
- **Repository licensing and metadata (PRs #128, #129, #135):** Added `AGENTS.md`, `llms.txt`, Apache-2.0 SPDX/copyright headers on OOT tools and Qwen4 sources, `LICENSES/MIT-exllamav3.txt`, and `.mailmap`.

### Performance
- **Qwen 4 lossless graph fusions, DFlash2/QSA delta kernels, and chained 100% BF16 HyperConn (PRs #139, #140, #141, #146; Closes #136, #137):**
  - Wave 1 (PR #139): Wired stock `gemm_nt_q_multi` (`M <= 16`, `chain=2`) for DFlash2 query/context and QSA `QG+K+V`, fused DFlash2 context norm+quant, concatenated pure-KTQ `ssm_ab`, and added tail `gather_rows` / sparse `output_hc` bypasses.
  - Wave 3 (PR #140): Added chained `dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`, and `qsa_work_pool_tail` in `libr4d_qwen4moe` (`0` spills, `0` scalar-audit violations).
  - Wave 2 + WMMA fix (PRs #141, #146): Added chained 100% lossless BF16 HyperConn kernels (`hc_write_bf16_chain`, 2-launch `hc_read_a`/`hc_read_aw` + `hc_up_mix` for `M <= 8`, 2-launch WMMA `16x16x16` tiled `hc_norm_down_tiled` + `hc_up_mix_tiled` for `M in 9..64`, `hc_write_read_bf16` aligned to stock `v2.6.0` `kRadSp_102`/`kRadSo_295`, and 4-row 1024-thread P2P AR write-read junctions).
- **`ktqi_moe` dispatch, decode K-split, and `h_a8` epilogue (PR #110, Closes #107):** Updated `moe_auto_pick` to dispatch by per-expert row density independent of rate, raised the sparse MoE decode threshold to `64` rows for `n_expert >= 128`, added decode K-split (`KTQI_MOE_KSN`: `+21.2%` TP1, `+47.2%` TP2, `+56.3%` TP4 in `test_moe --bench`), and added opt-in `KTQI_MOE_H_A8=1` fused `a8g128` epilogue.
- **`ricursive_ktq` / `libr4d_ricursive` RDNA 4 fusions (PR #58):** Added chained vectorized `swiglu_clamped` and trunk / DFlash2 fusions.

### Fixed
- **`ktqi.so` gfx12 load guard and kernel ABI guards (PR #123, Closes #95):** Added `rad_plugin_open()` KFD gfx12 guard in `ktqi.so`, kept `embed_ktqi` `M == 64` chainable, restored 4 missing `kChained` rows, and added a null guard in `libr4d_hy4flash` `rad_plugin_freed()`.
- **Wave 1 hardening (#92 to #96, #102 to #104; PRs #86, #112, #114 to #118):**
  - Set `out->enc_merge` in `qwen35_ktq` and `qwen4_ktq` `probe()` (#92).
  - Aligned `ktqquant` Gemma 4 PLE/MTP stems and recipe validation (#93).
  - Guarded `RAD_DT_INVALID` after `rad_kv_cache_dtype` in `qwen4_ktq`, `gemma4_ktq`, and `ricursive_ktq` (#94).
  - Fixed `ricursive_ktq` R16 rerank TP check, `qwen4_ktq` `RADIANCE_EXPERTS_WHOLE`, and DFlash2 header guard (#96).
  - Removed dead headers and unbuilt export blocks, hardened probe RAII and `ktqi` edge checks (#102), and synced parity docs and plugin READMEs (#104).
- **Qwen 4 DFlash2 TP4 and review hardening (PR #119, commit `34a576e`, reported by [@rkcth](https://codeberg.org/rkcth)):** Fixed rotated `i8` (`w8h`) KV scale spans when `world > n_head_kv_all`, guarded `gated_had_quant_i8g` and `qkv_norm_rope_kv_store`, replicated `kv_draft` when `repl_layers` is active, and decided `repl_layers` before `drafter_geom()`.
- **Pre-`r0.6.0` audit fixes (PR #135, Closes #111):** Gated Hy4 fault-injection env hooks (`RADIANCE_HY4_DFLY_SABOTAGE`, `RADIANCE_HY4_DFLY_TEST_BREAK`, `RADIANCE_HY4_TEST_RING`) behind `KTQ_TEST_HOOKS` (test targets only), added `tools/lint_repo.py` to CI, fixed `tools/release_notes_draft.py` contributor mapping (`Hero -> Hero422`, `Reported-by:`, `chore`), packaged `CHANGELOG.md` / `docs/` / `LICENSES/` in release tarballs, and resolved documentation contradictions.

### Verified
- Clean-room `-DCMAKE_BUILD_TYPE=Release` build against unmodified stock Radiance `v2.6.0` SDK (ABI 48, `gfx1201`): `198/198` targets, `31/31` host unit and ABI 48 claim tests, `9/9` isolated per-plugin `Release` builds PASS, `12/12` live R9700 GPU `ctest` checks (`ktqi`, `libr4d_hy4flash`, `libr4d_ricursive`, `libr4d_qwen4moe`), `12/12` OOT plugins via `rad-info --plugins` (overlay and standalone), `rad-schemas` `338` shared / `0` disagree across all stock `v2.6.0` + OOT kernel plugins, `chain_scalar_audit_oot.py` `1,299` chained kernels (`1,209` keep `s_dcache_inv`, `90` skip it, `0` scalar loads behind acquire), `0` VGPR spills across all `168` compiled device kernels in `libr4d_qwen4moe`, `54/54` Python tool tests, `tools/validate_ci_configs.py`, and `tools/lint_repo.py` PASS.
- `tools/smoke_docker_oot.sh --tarball` against unmodified `stilldeadcode/radiance:2.6.0`: bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `12` OOT plugins active, stock retained, `0` schema disagreements, `radiance --help` OK, tarball verified via `sha256sum -c`).
- Live 2x R9700 (`300 W`, TP2 P2P exact, `i8` KV) `Qwen/Qwen4-35B-A3B` `ktq-v1` `m464` (100% BF16 HyperConn, hybrid `i8a8h` trunk, unrotated `i8` head, BF16 Vision/Video, DFlash2, lossless FP8 PLE in RAM, `41.65 GiB` on disk) on unmodified `stilldeadcode/radiance:2.6.0`:
  - Exact KLD vs BF16 ref (`bf16` KV): `eval160_v2` `gen+asst` mean **`0.02113`** (`Top-1 94.60%`, `p99.9 1.0373`), full `eval160_v2` mean **`0.12963`** (`Top-1 91.53%`, `PPLx 1.0035x`), `wikitext2` mean **`0.03950`** (`Top-1 91.96%`, `PPLx 1.0007x`).
  - Controlled 5-trial A/B on `493a8fc` (`max-num-seqs: 8`, 100% identical greedy output across all configs): pure `v2.6.0` baseline `c=1 code 343.1 / prose 246.7 / c=8 agg 987.5 t/s` -> `libr4d_qwen4moe` full **`c=1 code 351.6 / prose 289.3 (+17.5%) / c=8 agg 1123.3 t/s (+13.8%)`**.

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.6.0` (ABI 48) port, KTQ migration and `radiance-ktq` rename, Qwen 4 hybrid `i8a8h` + `ktq-v1` MoE and `libr4d_qwen4moe` chained RDNA 4 fusions, `ktqi_moe` dispatch/K-split optimizations, GPU gate and release tooling, and R9700 verification.
- [@rkcth](https://codeberg.org/rkcth): Hardening review catches on DFlash2 `repl_layers` / `kv_draft` / optional op guards (`34a576e`) and Qwen vision `enc_merge` / `RAD_DT_INVALID` fixes.

Full Changelog: https://git.stilldeadco.de/ktquant/radiance-ktq/compare/exl3-2.5.0-r0.5.1...ktq-2.6.0-r0.6.0

## exl3-2.5.0-r0.5.1 (2026-12-04)

> **Upgrade note (Radiance `v2.5.0` / Plugin ABI 47):** This release targets unmodified stock `stilldeadcode/radiance:2.5.0` (Plugin ABI 47). Upstream Radiance `v2.5.0` removed in-tree `exl3i`, `exl3quant`, and EXL3 architecture plugins, making `radiance-exl3-oot` the standalone EXL3-V3 provider with zero plugin shadowing. Use `exl3-2.4.1-r0.5.0` if you stay on Radiance `v2.4.1` (ABI 46).

### Changed
- **Radiance `v2.5.0` (Plugin ABI 47) and `libgeneric` support (PR #61, Closes #60):**
  - Updated CMake (`find_package(radiance 47 REQUIRED)`, `exl3_require_abi47()`), `install.sh`, `tools/verify_oot.sh`, `tools/smoke_docker_oot.sh`, `Dockerfile.build`, and `Dockerfile.overlay` to target stock Radiance `v2.5.0` (ABI 47) alongside `libgeneric.so`, and defaulted CMake and `verify_oot.sh` builds to `-DCMAKE_BUILD_TYPE=Release`.
  - Added `common/exl3_arch/rad_block_dflash2_exl3.h` carrying the EXL3 `exl3i_rerank` (`op_rr_ext`) and `embed_exl3i` (`op_embed_ext`) hooks on top of Radiance `v2.5.0` `DraftHeadQ2` / `Dflash2`.
  - Updated `gemma4_exl3`, `ricursive_exl3`, `qwen35_exl3`, `qwen35moe_exl3`, `qwen4*_exl3`, and `nemotronh_exl3` for Radiance `v2.5.0` `arch/common/` headers (`rad_gemma4_common.h`, `rad_block_dflash1.h`, `rad_block_dflash_common.h`).
- **Pruned `libr4d_qwen4moe.so` by `93.7%` (`6.2 MB -> 392 KB`):** Stock Radiance `v2.5.0` `libr4d.so` now natively provides Qwen4-35B-A3B QSA paged attention (`head_dim=256`, `block_size=4`, `gqa=8/4` across `bf16`/`i8`/`i4r`/`i6r`) and DFlash2 sliding-window attention (`head_dim=128`, `gqa=8`, `block_size=16`). Removed all 20 redundant attention rows (8 files, `-2,216` net lines across the PR) so `libr4d_qwen4moe.so` keeps only `qsa_score_bf16_h16` (`1` kernel, `1` schema, level-2 chained) for Qwen4 dense models with `9..16` indexer heads. Updated `examples/qwen4-35b-a3b-tp2.yaml` to run directly on stock `"libr4d,libavx,exl3i,spechub"`.
- **Versioning policy (`CONTRIBUTING.md`):** Decoupled planning milestones from hardcoded Radiance versions (`r0.6.0`, `r0.7.0`, `r1.0.0`) and documented `PATCH` bumps (`r0.5.1`) for Radiance ABI compatibility ports between planned `MINOR` feature milestones.

### Verified
- Clean-room `-DCMAKE_BUILD_TYPE=Release` build against unmodified stock Radiance `v2.5.0` SDK (ABI 47, `gfx1201`): `194/194` targets, `31/31` host unit and ABI 47 claim tests, `9/9` isolated per-plugin `Release` builds PASS, `10/10` live R9700 GPU `ctest` checks (`exl3i` + `libr4d_ricursive_gpu_test`), `15/15` OOT plugins via `rad-info --plugins` alongside all stock `v2.5.0` plugins (`libgeneric.so`, `libr4d.so`, `libavx.so`, `glm.so`, `spechub.so`, `0` shadowing), `rad-schemas` `326` shared / `0` disagree, `chain_scalar_audit_oot.py` `1,185` chained kernels (`1,110` keep `s_dcache_inv`, `75` skip, `0` scalar loads behind acquire), `24/24` Python tool tests, and `tools/lint_repo.py` PASS.
- `tools/smoke_docker_oot.sh --tarball` against unmodified `stilldeadcode/radiance:2.5.0`: bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `15` OOT plugins active, stock retained, `326` shared / `0` disagree, `radiance --help` OK; `42.0 MiB` / `43,987,949`-byte `Release` tarball verified via `sha256sum -c`).
- Live 2x R9700 TP2 serving smoke on unmodified `stilldeadcode/radiance:2.5.0` with `Qwen/Qwen4-35B-A3B` EXL3-V3 K5.5 + DFlash2 + lossless FP8 E4M3 PLE (`ngram-placement: ram`, `kv-cache-dtype: i8`, `tp-wire: exact`, `EXL3I_INT8_VERIFY=1`, stock `"libr4d,libavx,exl3i,spechub"` with `libr4d_qwen4moe.so` unloaded): `0` warnings, `chained launches: on`, `537.7 tok/s` Code, `585.2 tok/s` Math, and `238.8 tok/s` OpenAI tool call PASS.

### Contributors
- [@keptn42](https://codeberg.org/keptn42): Radiance `v2.5.0` (Plugin ABI 47) port, `rad_block_dflash2_exl3.h`, `libr4d_qwen4moe` pruning, `libgeneric` / `smoke_docker_oot.sh` updates, and live R9700 verification (PR #61).

Full Changelog: https://codeberg.org/keptn42/radiance-exl3-oot/compare/exl3-2.4.1-r0.5.0...exl3-2.5.0-r0.5.1

## exl3-2.4.1-r0.5.0 (2026-12-04)

> **Upgrade note (`EXL3I_IFACE_VERSION` 6 -> 7):** Because the `exl3i` A8/AQ threshold dropped from 512 to 129 rows, update `exl3i.so` and all architecture plugins together from this release. Pairing rebuilt architecture plugins with an older `exl3i.so` fails cleanly at load time instead of hitting a runtime shape mismatch.

### Added
- **Day-0 Qwen4 EXL3-V3 plugins and `libr4d_qwen4moe` delta kernels (PR #54, PR #56, Issue #55):**
  - Added `qwen4moe_exl3.so` (`qwen4_moe`), `qwen4exp_exl3.so` (`qwen4_exp`), and `qwen4_exl3.so` (`qwen4` dense) with hybrid GDN + QSA sparse attention, wide GatedResidual (HyperConn), Per-Layer Embedding (PLE), native 1-layer QSA MTP, 27-block BF16 vision/video tower, and control vectors.
  - Added strict delta kernel plugin `libr4d_qwen4moe.so` (`21` kernels, `2` schemas): QSA paged attention (`head_dim=256`, `block_size=4`, `gqa=8` for TP1/TP2 and `gqa=4` for TP4 across `bf16`/`i8`/`i4r`/`i6r`), sliding-window DFlash2 attention (`head_dim=128`, `gqa=8`, `block_size=16`, `window >= 1`, `bf16` and `i8` KV, level-2 chaining on decode), and `qsa_score_bf16_h16` (`9..16` indexer heads).
  - Wired stock Radiance `Dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`) into `qwen4*_exl3` tapping `layers[target_id + 1].hc_mix.read_pieces` (matching SGLang's `attn_boundary.prepare` capture site with zero extra contraction ops) and `exl3i_rerank` directly against `output.weight` at TP1/TP2/TP4 (zero extra VRAM).
  - Added `plugins/exl3quant/recipes/qwen4-35b-a3b-exl3.recipe` and `qwen4-35b-a3b-exl3-df2.recipe` defaulting to lossless FP8 E4M3 PLE (`scale_value=0.005126953125`, halving PLE from `38.15 GiB` to `19.07 GiB` so `ngram-placement: ram` stays resident in host RAM), plus `examples/qwen4-35b-a3b-tp2.yaml` (`tp-wire: exact`, `ngram-placement: ram`, DFlash2 defaults).
- **Plugin maturity policy and CI guardrails (`5607c03`):** Documented `Early Preview` / `Beta / WIP` / `Stable` entry, promotion, and demotion criteria in `CONTRIBUTING.md` and `README.md`, and added `tools/tests/test_oot_plugin_lists.py` to keep plugin lists in sync across `verify_oot.sh`, `smoke_docker_oot.sh`, `package_release.sh`, and `chain_scalar_audit_oot.py`.

### Performance
- **`exl3i` dense kernel optimizations (PR #53 by [@Hero422](https://codeberg.org/Hero422)):**
  - Lowered the A8 two-pass prefill and `exl3i_actq` AQ producer threshold from `512` to `129` rows (`EXL3I_IFACE_VERSION` 6 -> 7).
  - Added K-split (`KS`) staged-slab verification across `17..128` rows (including `MT=2,3` workgroup-row tiles and `DQ` scaling), `DEC_PREP` single-rotation decode past 1.5M work, multi-workgroup `exl3i_actq` RMSNorm up to `128` rows (was `8`), opt-in `EXL3I_INT8_VERIFY=1` for `17..128`-row speculative verify (including batch-4 DFlash2 LDS staging), and `exl3i_mad_gemv_kernel` `waves_per_eu` cleanup eliminating pre-existing VGPR spills across all 176 integer specializations (`0` spills).
  - Added `docs/PERFORMANCE.md` and `bench_twopass --fuseoff`.
- **Zero-spill `waves_per_eu(6, 6)` on `exl3i_a8_gemmd_kernel` and `exl3i_a8_gemm_kernel` (PR #57):** Made `bm`/`bn` wave-uniform in `raster()` via `__builtin_amdgcn_readfirstlane` and anchored epilogue `e_lane` derivations below the K loop via `asm("" : "+v"(e_lane))`, bringing all 11 `exl3i_a8_gemmd_kernel` specializations and `exl3i_a8_gemm_kernel` to `238/240` VGPRs with `0` spills and `0 B` scratch. Live R9700 cold A/B vs `(5, 5)` (K4 `mad`, bit-exact hashes): layer mean `-2.5%` (`M=129`), `-2.6%` (`M=256`), **`-6.2%`** (`M=512`, `2865.8 -> 2687.1 us`), `-4.4%` (`M=1024`), **`-5.6%`** (`M=2048`, `9219.9 -> 8705.8 us`); `gate_up` `145.5 -> 162.9 TFLOP/s` (`-10.7%`) at `M=512` and `170.8 -> 182.6 TFLOP/s` (`-6.4%`) at `M=2048`.
- **Live R9700 `Qwen/Qwen4-35B-A3B` EXL3-V3 K4 (unmodified `stilldeadcode/radiance:2.4.1`, 230 W, `tp-wire: exact`, `kv-cache-dtype: i8`):**
  - Native MTP (`blk.40` K4, TP2): `229.1 tok/s` Code, `246.1 tok/s` Math, QSA 5.8K long-context needle PASS, OpenAI tool calls PASS, 27-block BF16 vision tower PASS.
  - DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`, `num-speculative-tokens: 7`, `draft-coupling: on`, `EXL3I_INT8_VERIFY=1`, TP2): **`AL = 5.237`** (`92.1%` pos-0 acceptance), **`320.7 tok/s` Code**, **`374.2 tok/s` GSM8K Think** at 230 W (cold-disk BF16 PLE). TP1 (`20.54 GiB` VRAM), Vision (`red`), and OpenAI tool calls PASS.
  - FP8 E4M3 PLE (`19.07 GiB` PLE, `38.39 GiB` total `.rad`, `ngram-placement: ram`): `-0.00031` mean KL delta vs BF16 PLE across `204,360` `gen+asst` positions (`0.03426` vs `0.03457`).

### Fixed
- **PR #53 review hardening:** Row-sliced `R16 + a8g128` launches above 128 rows to prevent `RAD_E_SCRATCH`, made `ks_scratch` monotonic across `16 -> 17` and `64 -> 65`, bumped `EXL3I_IFACE_VERSION` to `7`, and expanded 129-row A8/AQ, KS slab, and R16 boundary tests.
- **Multi-architecture hardening sweep:**
  - `qwen35_exl3` / `qwen35moe_exl3` (PR #52): hardened MM/MTP/DFlash paths, updated recipes, and wired TP2 fusions.
  - `gemma4_exl3` (PR #51): fixed TP4 KV spans, added 26B-A4B recipe, and optimized MoE wiring.
  - `nemotronh_exl3` (PR #47): hardened C-RADIO / LiLiCorr paths and wired MoE `SideOps`.
  - `ricursive_exl3` / `libr4d_ricursive` (PR #48): hardened DFlash2, added GPU tests, and optimized delta kernels.
  - `bailing_exl3` (`77fb7ca`): hardened MTP/KDA/MLA, added Ling-3.2 recipe, and fixed prefetch wiring.
  - `hyv4flash` (`6874542`): hardened Engram/QSA guards, pruned legacy Phase-C code, and trimmed disk path.
  - `exl3quant` and common (`f45ec87`): hardened `exl3_dense_op`, `MoeQEXL3`, and recipe checker tools; aligned serving YAMLs in `examples/` (`99cc144`).

### Verified
- Clean-room `-DCMAKE_BUILD_TYPE=Release` build against unmodified stock Radiance `v2.4.1` (ABI 46, `gfx1201`): `197/197` targets, `31/31` host unit and claim tests, `9/9` isolated per-plugin `Release` builds PASS, `9/9` live R9700 GPU `ctest` checks (`exl3i`), `15/15` OOT plugins via `rad-info --plugins`, `rad-schemas` `345` shared / `0` disagree across all stock `v2.4.1` kernels, `chain_scalar_audit_oot.py` `1,243` chained kernels (`1,110` keep `s_dcache_inv`, `133` skip, `0` scalar loads behind acquire), `24/24` Python tool tests, and `tools/lint_repo.py` PASS.
- `tools/smoke_docker_oot.sh --tarball` against unmodified `stilldeadcode/radiance:2.4.1`: bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `15` OOT plugins active, stock retained, shadowed clean, `345` shared / `0` disagree, `radiance --help` OK; `43.9 MiB` `Release` tarball verified via `sha256sum -c`).

### Contributors
- [@Hero422](https://codeberg.org/Hero422): `exl3i` dense kernel performance optimizations (PR #53: 129-row A8/AQ threshold, KS slab verify, opt-in `EXL3I_INT8_VERIFY`, `DEC_PREP`, `exl3i_mad_gemv` spill removal, `docs/PERFORMANCE.md`).
- [@keptn42](https://codeberg.org/keptn42): Qwen4 EXL3-V3 plugins, `libr4d_qwen4moe`, DFlash2 wiring, FP8 PLE recipes, PR #53 review fixes and zero-spill `gemmd` `(6, 6)` tuning (PR #54, PR #56, PR #57), and multi-architecture hardening (PR #47, PR #48, PR #51, PR #52).

Full Changelog: https://codeberg.org/keptn42/radiance-exl3-oot/compare/exl3-2.4.1-r0.4.0...exl3-2.4.1-r0.5.0

## exl3-2.4.1-r0.4.0 (2026-12-03)

First release using the 3-part SemVer tag scheme (`exl3-<radiance>-r<MAJOR>.<MINOR>.<PATCH>`).

### Added / Changed
- **`libr4d_hy4flash` Delta Plugin (Issue #8, Phase A + Phase B):** Pruned 35 stock HIP compilation units (`53 -> 19` HIP units, `209 -> 177` full build targets, `-22,672` lines in Phase B alone) so `libr4d_hy4flash.so` ships only Hy4-specific kernels and relies on stock `libr4d.so` for all generic ops. Extracted Hy4-unique `moe_gather_inv_i8g` (K-19) into standalone `r4d_moe_gather_i8g.hip`, trimmed `r4d_ar_entry.hip` to `ar_rmsnorm_ihc_junction`, and pruned `r4d_rows.cpp` to exact Hy4 schemas (`0` orphan schemas). Unstripped `libr4d_hy4flash.so` shrank from `181 MB` to `29 MB` (`25 MB` stripped, `9.16 MiB` gzipped, `-83.7%`), cutting the `gfx1201` release tarball from `60 MB` (`r3.2`) to `27.2 MiB` (`28,477,027` bytes).
- **`gemma4_exl3` aligned with shared EXL3-V3 MoE stack (Issue #10):** Extracted shared `common/exl3_arch/exl3i_moe_bank.h` (`rad::exl3::Exl3iMoeBank`) used by both `MoeQEXL3` and `Gemma4Moe`. Added width-sharded TP2/TP4 support (`RADIANCE_EXPERTS_WHOLE=1` EP fallback) and `SideOps` dense-arm interleaving to `Gemma4Moe`, with expanded host unit and lint-step tests.
- **Public Codeberg workflow and CI:** Added CPU CI workflow (`.forgejo/workflows/ci.yml`), Markdown-only issue templates (`.gitea/ISSUE_TEMPLATE/`), `tools/lint_repo.py` (`Markdown-only`, STE01 ASCII, script syntax, and YAML validation), and updated `CONTRIBUTING.md` for SemVer release tags and contributor attribution.

### Performance
- **Hy4-flash trunk fusions (`hyv4flash` + `libr4d_hy4flash`):** Wired F12 (`hc_enter`), F20 (`engram_ids_multi`), F27 (`engram_gate_ihc_attn`), and chained `wht128` `kv_project_wmma` (`-18` dispatches and `-25` unchained barriers per step, `-20%` GPU idle bubble, 12/12 bit-exact greedy parity, `0.000000` full-vocab KL drift).
- **Phase B delta plugin live parity (2x R9700, 230 W, unmodified `stilldeadcode/radiance:2.4.1`, `hy4-flash-exl3-v3-m350.rad`, `i8` KV, DFly2 depth 5 + coupling):** 7/7 bit-exact greedy parity against `exl3-2.4.1-r3.2` at speed parity (`146.33 tok/s` warm `c1` coding no-think, `96.65 tok/s` `c1` prose, `94.64 tok/s` `c1` coding thinking, `397.18 tok/s` `c8` aggregate).

### Fixed
- **Ripple-65B serving example and docs:** Added `spechub` to `server.kernels` in `examples/ripple-65b-tp2.yaml` and `examples/README.md`, removed incompatible `draft-coupling: on` at `num-speculative-tokens: auto` (depth `15 > 8`), and documented stock `v2.4.1` `core/text/chatfmt.cpp` Hermes `TAG_WITH_JSON` tool-call limits and `bailing_exl3` `i8` KV upstream limits (`Issue #9`) in `docs/FEATURE_PARITY.md`.
- **Read-only source verification (`tools/verify_oot.sh`):** Wrote the `exl3_recipe_check.py` `py_compile` output under `$WORK/` instead of `$SRC/` so clean-room `:ro` container builds pass cleanly.
- **Credits and README:** Added direct attribution for Dylan Johnston in `README.md` and `NOTICE`, added repo Goal, Policy, and Maintainers sections, and removed hardcoded release tags from generic README examples.

### Verified
- Clean-room build against unmodified stock Radiance `v2.4.1` (ABI 46, `gfx1201`): `177/177` targets, `27/27` host unit and claim tests, `11/11` OOT plugins via `rad-info --plugins`, `rad-schemas` `345` shared / `0` disagree against all stock `v2.4.1` kernels, `chain_scalar_audit_oot.py` `987` chained kernels (`912` keep `s_dcache_inv`, `75` skip, `0` bad), `8/8` isolated plugin builds PASS.
- `tools/smoke_docker_oot.sh --tarball` against unmodified `stilldeadcode/radiance:2.4.1`: bind-mount and `Dockerfile.overlay` checks PASS (default uid and `--user 1000:1000`, `11` OOT plugins active, stock retained, shadowed clean, `rad-schemas` `0` disagree, `radiance --help` OK).

### Contributors
- [@keptn42](https://codeberg.org/keptn42): `libr4d_hy4flash` Phase A + Phase B delta plugin pruning (Issue #8), `gemma4_exl3` shared `Exl3iMoeBank` alignment (Issue #10), Hy4-flash trunk fusions, public Codeberg CI and `lint_repo.py` workflow, and release verification.

## exl3-2.4.1-r3.2 (2026-12-03)

### Added
- **X-07 `i8` latent KV cache for Hy4-flash on stock ABI 46 (Issue #4, reported and diagnosed by [@krisf](https://codeberg.org/krisf)):** Enabled `--kv-cache-dtype i8` for `hyv4flash` on unmodified stock Radiance `v2.4.1` without core patches (`kv_latent_sparse` `656 B/row` WHT-128 rotated int8 latent + BF16 RoPE, `8.44 KiB/token`, `351,540` tokens in `3.04 GiB` VRAM per card at TP2, `1,048,588` tokens in `8.71 GiB` VRAM per card at TP4, `1.99M` tokens in `16 GiB` host prefix cache, full-vocab 160-doc KL `0.012835` vs BF16 KV `0.012707`, top-1 `96.714%` vs `96.706%`).
- **Width-sharded EXL3-V3 MoE across 4 architectures:** Enabled per-rank width-sharded `gate_up` (`RAD_SHARD_ROW` with `row_parts`) and `down` (`RAD_SHARD_COL`) in `exl3i` (`moe.c`), `rad_block_moe_q_exl3.h`, `hyv4flash`, `qwen35moe_exl3`, `bailing_exl3`, and `nemotronh_exl3` whenever `n_ff_exp` divides `128 * world`, with `RADIANCE_EXPERTS_WHOLE=1` / `RADIANCE_HY4_EXPERTS_WHOLE=1` fallbacks.
- **New `exl3i` MoE decode and prefill kernels:** Added `mad` `sudot4` byte-sum `dot_run` GEMV (`kDotRows=2`, `0` VGPR spills), INT8 WMMA (`wmma_i32_16x16x16_iu8`) MoE tile (`-19.4%` to `-26.9%` at `M=64`), unified empirical `(W_moe, T, m)` `auto` selector (`EXL3I_MOE_MODE=auto|f16|dot|i8`), deduplicated decode `moe_rotate`, and dropped the decode `exl3i_moe_units_kernel` launch via direct LDS run scan.
- **Verification and test coverage:** Added `tools/smoke_docker_oot.sh` (bind-mount and `Dockerfile.overlay` checks on unmodified `stilldeadcode/radiance:2.4.1`), `tools/gpu_check_kda_fusion.sh`, `tools/gpu_check_chaining_matrix.sh`, `plugins/hyv4flash_exl3/tests/hyv4flash_test.cpp`, `test_moe --bench` microbenchmark and multi-mode parity/boundary regressions, and `--weight-prefetch` / `--draft-coupling` / `rad_arch_probe()` host tests across all 7 architecture plugins.

### Performance
- **Hy4-flash EXL3-V3 (`m350`, unmodified `stilldeadcode/radiance:2.4.1`, 230 W):**
  - **TP4 (`all_vram`, width-sharded `W=384`, X-07 `i8` KV, DFly2 depth 5 + coupling):** `238.42 tok/s` `c1` coding (`reasoning_effort: none`, 3/3 bit-exact), `162.54 tok/s` `c1` coding (`thinking: high`), `771.16 tok/s` `c8` wall aggregate (`533.71 tok/s` thinking), `4,212 tok/s` `pp8k`, `1,048,588` KV tokens in VRAM.
  - **TP2 (`pin 0.72`, `host-pool-mib: 18500`, X-07 `i8` KV, K-19 `moe_gather_inv_i8g`, width-sharded `W=768`):** `96.18 tok/s` `c1` coding, `295.93 tok/s` `c8` wall aggregate (`+25.6%` over `r3.1` EP BF16 KV baseline `235.55 tok/s`), `2.93x` faster `4.5K` prefix-cache hit (`2.34 s -> 0.80 s`).
- **Ornith-1.5-35B-A3B EXL3-V3 (2x / 1x R9700, 230 W, `kv-cache-dtype: i8`):**
  - **K4.5v + MTP (`depth 3`, `--draft-coupling on`):** `311.75 tok/s` `c1` coding (max `312.75`, `+3.3%` vs EP `f16`) and `982.93 tok/s` `c8` aggregate at TP2; `210.10 tok/s` `c1` and `663.22 tok/s` `c8` at TP1.
  - **K4.5 + DFlash v1 (`block_size=16`, `depth 15`):** `265.89 tok/s` `c1` coding, `236.72 tok/s` `c1` reasoning (`+17.8%` vs EP `f16`), and `751.25 tok/s` `c8` aggregate (`+5.5%` vs EP `f16`) at TP2; `183.96 tok/s` `c1` and `502.41 tok/s` `c8` at TP1.
- **K-19 `moe_gather_inv_i8g` fusion:** Eliminated `41` `had_quant_act_i8g` launches/step in `hyv4flash` (`RADIANCE_HY4_FUSE_GATHER_Q8=0` fallback).

### Fixed
- **Ripple-65B-Preview / DFlash2 fixes (PR #3 by `rkcth`):** Masked padded vocab rows (`vocab_real`) on the coarse 2-bit DFlash2 draft head, split hybrid drafter KV into `kv_draft_win` (`window=4096`) and `kv_draft_full` (`training_context=16384`, reclaiming `~2.2 GiB/card`), declared `<think>` chat format in `ricursive_exl3`, added `-ffp-contract=off` for `r4d_valres.hip` and aligned lambda shape dtype to `RAD_F32` in `libr4d_ricursive`, and dropped the redundant int8 `dflash.rerank_head.weight` from `ripple-65b-preview-exl3.recipe`.
- **RDNA 4 LDS barrier correctness in `exl3i`:** Added `s_wait_dscnt 0` before `s_barrier_signal` in `lds_barrier()` (`exl3r4d_common.hip.h`, `exl3i_8a8.hip.h`).
- **Stock `v2.4.1` parity and safety fixes:** Wired `pf_weight` / `prefetch_beside` (`--weight-prefetch`) and `--draft-coupling on` across `qwen35_exl3`, `qwen35moe_exl3`, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, and `ricursive_exl3` (with clean `RAD_E_UNSUPPORTED` refusals on uncoupled drafters); fixed `MtpHeadEXL3` BF16 `lm_head` to emit `logits_gemm` (`RAD_F32`); cleared tree mode when `--draft-coupling on` is active; added `draft_pass`, rank, and slot bounds guards; removed dead calibration and non-EXL3 MoE paths from `hyv4flash`; hardened `Dockerfile.overlay` and `install.sh`.

### Docs
- Updated `examples/hy4-flash-tp2.yaml`, `examples/hy4-flash-tp4.yaml`, and `examples/README.md` (`kv-cache-dtype: i8`, `spechub` kernel, `max-num-seqs: 8`, `memory.gpu-headroom-mib: 128`, `libr4d` alongside `libr4d_hy4flash`).
- Updated `README.md`, `docs/FEATURE_PARITY.md`, and `docs/CLEANUP_AND_OWNERSHIP.md`, and added `CONTRIBUTING.md` and `.gitea/PULL_REQUEST_TEMPLATE.md`.

## exl3-2.4.1-r3.1 (2026-12-02)

### Fixed
- **Stock `stilldeadcode/radiance:2.4.1` schema compatibility (Issue #1):** Removed the stray 10th `w2` operand from `router_sigmoid_topk_scatter` and the stray `chained` param from `rmsnorm_had_quant_i8g` in `libr4d_hy4flash` (matching stock `libr4d.so` and `libhalo.so` schemas, with `rmsnorm_had_quant_i8g` wired through standard ABI 46 `rad_kernel_chain`), and removed `RAD_INT("chained", 1)` from `hyv4flash_exl3` declarations. All 11 OOT plugins now load alongside all stock `stilldeadcode/radiance:2.4.1` plugins via `RADIANCE_HOME=/plugins:/opt/radiance/share/radiance` with `0` schema disagreements.
- **Docker overlay build on `stilldeadcode/radiance:2.4.1` (Issue #2):** Rewrote `Dockerfile.overlay` as a runtime-only overlay on top of `stilldeadcode/radiance:2.4.1` accepting either a prebuilt release `.tar.gz` or an unpacked plugin directory (`PLUGIN_SRC`), and fixed `ENV RADIANCE_HOME=/opt/radiance-exl3-home:/opt/radiance/share/radiance` so stock plugins are preserved. Added `Dockerfile.build` and `install.sh --no-stock-links` for source builds inside a Radiance SDK builder image.
- **Combined overlay verification gate:** Updated `tools/verify_oot.sh` to run `rad-info --plugins` against combined `RADIANCE_HOME=<oot>:<stock>` and diff `rad-schemas` against every stock kernel `.so` (including `libr4d.so`, `libhalo.so`, `libr3d.so`, `libref.so`, `libavx.so`, `glm.so`, and `spechub.so`).

### Docs
- Added the EXL3-first (`mad`) rationale and Model Support and Roadmap tables (Stable vs Work in Progress / Beta / Early Preview) in `README.md`.
- Marked `Ripple / Ricursive 65B` (`ricursive_exl3.so`, `libr4d_ricursive.so`) explicitly as Experimental / Early Preview (model in work).
- Linked `Ling 3.0 Flash Sante` to `https://huggingface.co/keptn/ling-3.0-flash-sante-exl3` and documented both Docker bind-mount and `Dockerfile.overlay` workflows.

## exl3-2.4.1-r3 (2026-12-02)

### Added
- `ricursive_exl3.so` and minimal delta kernel plugin `libr4d_ricursive.so` (`921 KB`, 6 custom ops) for Ripple-65B-Preview EXL3-V3 MoE, including `exl3quant` recipe `ripple-65b-preview` and `examples/ripple-65b-tp2.yaml`.
- 100% out-of-tree Hy4-flash `ngram-placement: disk` support in `libr4d_hy4flash.so` (`hy4_host_embed_lookup_q` + `rad_kernel_fetches_rows`): per-row `[n_vocab, 1]` FP8 E4M3 scales (`RowScale`), 8-way CLOCK row cache, `O_DIRECT`, and `io_uring` with automatic `pread` fallback on unmodified stock `radiance v2.4.1`.
- `control_vector_ok = 1` (`HcProject`, `--control-vector`) across all 7 EXL3 architecture plugins (`qwen35_exl3`, `qwen35moe_exl3`, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `hyv4flash`, `ricursive_exl3`).
- `qwen35_exl3` and `qwen35moe_exl3` stock `v2.4.1` parity: `state_f16_ok = 1` (`--state-cache-dtype f16`), `tree_pays = 1` (`--draft-tree`), `prefetch_beside` (`--weight-prefetch`), and TP2/TP4 `exl3i_rerank`.
- Automated ABI 46 chained scalar-load ISA audit (`tools/chain_scalar_audit_oot.py --check`) integrated into `tools/verify_oot.sh` covering `exl3i.so`, `libr4d_hy4flash.so`, and `libr4d_ricursive.so`.
- `docs/FEATURE_PARITY.md`, `docs/CLEANUP_AND_OWNERSHIP.md`, `examples/hy4-flash-tp4.yaml`, and `CHANGELOG.md`.

### Performance
- `MoeQEXL3` `SideOps` shared-arm overlap (`shared_side`) in `hyv4flash`: **+7.0% PP 9k** (`3,110.5` vs `2,905.9 tok/s` on 2x R9700 `m350`) with exact greedy parity.
- Hy4-flash `ngram-placement: disk` on unmodified stock `v2.4.1`: **-59.1 GiB host RAM** (`88.65 GiB -> 29.55 GiB`), **2.2x faster startup** (`348 s -> 156 s`), and `79.97 tok/s` warm decode (`-3.6%` vs RAM even from spinning HDD) with exact greedy parity.
- `libr4d_hy4flash`: hoisted `mla_sink` `rope_pos`, chained remaining decode rows, and added opt-in `R4D_NT_WEIGHTS` streaming loads.

### Fixed
- `hyv4flash` and `bailing_exl3`: cleanly refuse `i8` latent KV on stock ABI and report `enc_merge`.
- `ricursive_exl3` / `libr4d_ricursive`: scalar-fenced GPU kernel chaining and tightened DFlash2 metadata validation.
- `exl3i`, `exl3quant`, and packaging: P2 audit fixes, replaced `tmpnam` with `mkdtemp` in `exl3quant_test.cpp`, and required `libr4d_ricursive.so` under `EXPECT_HIP=1` in `tools/verify_oot.sh`.

### Verified
- Clean-room build against unmodified stock Radiance `v2.4.1` (ABI 46, `gfx1201`): `209/209` targets, `26/26` host unit and claim tests, `11/11` OOT plugins via `rad-info --plugins`, `rad-schemas` `240` shared / `0` disagree, `chain_scalar_audit_oot.py` `4,106` chained kernels / `0` bad, `8/8` isolated builds PASS.
- Live 2x R9700 parity on `hy4-flash-exl3-v3-m350.rad` (stock `v2.4.1`): `ram_side1 == ram_side0` exact, `disk_side1 == ram_side0` exact.

## exl3-2.4.1-r2 (2026-12-02)

### Added
- ABI 46 GPU kernel chaining (`rad_kernel_chain`, `r4dchain`) across all 9 `exl3i` device rows with `chain_pays = RAD_CHAIN_ALWAYS` in all EXL3 architecture plugins.
- Automatic `DFly2` depth-5 probing in `hyv4flash.so` and `--draft-coupling on` compatibility on stock `v2.4.1`.
- Non-temporal expert weight loads (`TH_LOAD_NT`) and 64-head prefill specialization in `exl3i`.

### Fixed
- Fixed duplicate `RAD_MAP_COPY` on `dfly.blk.0.attn_norm.weight` in `hyv4flash.cpp` when probing optional DFly2 weights.
- Fixed `bailing_exl3` KDA projection fusion and `exl3quant` recipe checks.

### Verified
- `186/186` build, all host and claim tests, `rad-schemas` `0` disagree, `7/7` isolated builds PASS.
- Live 2x and 4x R9700 BetterBench 0.6.1 on stock `v2.4.1` (`hy4-flash m410` TP4: `212.2 tok/s` combined decode / `4,582 tok/s` PP64k; `m350` TP2: `107.5 tok/s` combined decode / `3,347 tok/s` PP64k, `0` GPU faults).

## exl3-2.4.1-r1 (2026-12-01)

### Added
- Initial out-of-tree Plugin ABI 46 monorepo for unmodified stock Radiance `v2.4.1` (`exl3i.so`, `libr4d_hy4flash.so`, `exl3quant.so`, `qwen35_exl3.so`, `qwen35moe_exl3.so`, `gemma4_exl3.so`, `bailing_exl3.so`, `nemotronh_exl3.so`, `hyv4flash.so`).
- One-command `install.sh`, `Dockerfile.overlay`, `tools/verify_oot.sh`, `tools/package_release.sh`, and ready-to-use YAML serving configs under `examples/`.
