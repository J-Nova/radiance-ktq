# Changelog

All notable changes to `radiance-exl3-oot` are documented in this file.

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
- [@keptn42](https://codeberg.org/keptn42)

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
