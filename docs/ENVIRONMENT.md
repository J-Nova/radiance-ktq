# Runtime Plugin Options and Environment Variables

This document lists all Plugin ABI 52/53 YAML `plugin-options:` and runtime, tuning, and diagnostic environment variables read by `radiance-ktq` plugins.
Normal serving does not require setting any tuning variable; every option defaults to the validated production path.

For standard engine loader variables (`RADIANCE_HOME`, `RADIANCE_KERNELS`, `ROCR_VISIBLE_DEVICES`), see [docs/BUILD.md](BUILD.md) and upstream [Radiance](https://codeberg.org/StillDeadcode/radiance).

## Stability Legend

- **Supported:** Stable user-facing or operational toggle.
- **Tuning:** Internal performance override for benchmarking or A/B sweeps; defaults are chosen automatically per model and hardware.
- **Debug / Test:** Diagnostic or fault-injection hook for tests and development; never enable in production.

## Plugin ABI 52 Per-Model Options (`plugin-options:` in `ktqi.so`)

Radiance `v2.12.0` (Plugin ABI 52) supports per-model plugin options in YAML (`plugin-options:`). `ktqi.so` exports five MoE options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/ktqi/rows.c`). Leaving an option at `auto` falls back to its environment variable.

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `moe-mode` | enum | `auto` | `auto`, `f16`, `dot`, `i8` | `KTQI_MOE_MODE` | Tuning | Override MoE matmul backend (`auto` uses `moe_auto_pick`). |
| `moe-h-a8` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_H_A8` | Tuning | Fuse compact `a8g128` quantization (`h_rot=3`) into `gate_up`/`up`/`up_ragged` `h_rot=1` epilogue on I8 prefill so `down`/`down_gather`/`down_ragged`/`down_ragged_gather` skips `moe_prep` (default `on` via `KTQI_MOE_H_A8=1`; decode stays `f16`; set `off` for `f16` consumers of prefill `h`). |
| `moe-i8-wide-mult` | int | `16` | `0..1024` | `KTQI_MOE_I8_WIDE` | Tuning | Enable wide `rw=64` prefill `I8` tiles at `T >= mult * n_expert` (`0` disables). |
| `moe-ksn` | enum | `auto` | `auto`, `1`, `2`, `4`, `8` | `KTQI_MOE_KSN` | Tuning | Force MoE decode K-split slice count (`1` disables K-split). |
| `moe-shared-suh` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_SHARED_SUH` | Tuning | Auto-detect layer-shared `suh == suh1` across routed experts on MoE INT8 prefill. |

## Plugin ABI 52 Per-Model Options (`plugin-options:` in `qwen4_ktq.so`)

`qwen4_ktq.so` exports per-model architecture options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/qwen4_ktq/qwen4_ktq_plugin.cpp`). Leaving an option at `auto` falls back to its environment variable.

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `f32-router` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_ROUTER` | Supported | Keep MoE router logits in `f32` through top-k (requires `libr4d_qwen4moe.so`; uses stock `gemm_nt_f32` plus `router_*_f32` kernels; off by default). |
| `f32-residual` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_RESID` | Supported | Keep the wide HyperConn residual stream `h` and write gains `inj` in `f32` (requires `libr4d_qwen4moe.so` and BF16 HyperConn mix weights; deterministic `M`-independent prefill; compatible with PLE, DFlash2, and native MTP; off by default). |
| `mtp-draft-head-q2` | enum | `on` | `auto`, `on`, `off` | none | Supported | Control 2-bit MTP draft head usage (`on` uses it when present, `auto` skips it when unreranked at `world > 1`, `off` always uses `lm_head`). |

## Plugin ABI 53 Per-Model Options (`plugin-options:` in `nemochonk_ktq.so` and `museglimmer_ktq.so`)

Both `nemochonk_ktq.so` and `museglimmer_ktq.so` export the 10 unified Layer-1 Sparse Engram Graft options (`plugins/common/rad_engram_l1_arch.h`). `nemochonk_ktq.so` additionally exports `expert-split` and `mtp-kv-fp8` (`12` options total). Leaving `engram-graft` empty or setting `engram-alpha: 0.0` is a strict bit-exact off-switch (0 ops, 0 buffers, 0 files opened).

| Option | Plugin(s) | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|---|
| `engram-graft` | `nemochonk_ktq`, `museglimmer_ktq` | string | `""` | file path | `RADIANCE_{NEMO,MUSE}_ENGRAM_GRAFT` | Supported | Path to Layer-1 Sparse Engram Graft adapter safetensors (`BF16` or `Q8_0 g128`; empty disables). |
| `engram-tables` | `nemochonk_ktq`, `museglimmer_ktq` | string | `""` | directory path | `RADIANCE_{NEMO,MUSE}_ENGRAM_TABLES` | Supported | Directory containing `engram-L1.json`, donor `tokenizer.json`, and either native `Q4 g64` (`engram-L1-q4-g64.safetensors`, 1 `pread`/head) or FP8 E4M3 (`model-00047-of-00048.safetensors` / `engram-L1.safetensors`). |
| `engram-alpha` | `nemochonk_ktq`, `museglimmer_ktq` | float | `1.0` | float (`>= 0.0`) | `RADIANCE_{NEMO,MUSE}_ENGRAM_ALPHA` | Supported | Residual scale factor for Engram graft update (`0.0` disables bit-exact). |
| `engram-cache-rows` | `nemochonk_ktq`, `museglimmer_ktq` | int | `65536` | positive int | `RADIANCE_{NEMO,MUSE}_ENGRAM_CACHE_ROWS` | Supported | 16-shard LRU row cache capacity in 256-dim BF16 rows for `pread` mode (ignored when `engram-preload: on`). |
| `engram-recipient-tok` | `nemochonk_ktq`, `museglimmer_ktq` | string | `""` | file path | `RADIANCE_{NEMO,MUSE}_ENGRAM_RECIPIENT_TOK` | Supported | Path to the recipient tokenizer (`tokenizer.json`, `tekken.json`, or the served `.rad` container) for token-to-UTF-8 bridging; required when `engram-graft` is active. |
| `engram-preload` | `nemochonk_ktq`, `museglimmer_ktq` | enum | `off` | `off`, `on` | `RADIANCE_{NEMO,MUSE}_ENGRAM_PRELOAD` | Supported | `mmap` the Layer-1 Engram table and pre-fault pages with `MADV_WILLNEED` into host RAM for zero `pread` syscalls. |
| `engram-suffix-bytes` | `nemochonk_ktq`, `museglimmer_ktq` | int | `64` | `64..256` | `RADIANCE_{NEMO,MUSE}_ENGRAM_SUFFIX_BYTES` | Tuning | Causal UTF-8 suffix window in bytes for donor BPE hashing (`64` default, `256` for v1 parity). |
| `engram-io-threads` | `nemochonk_ktq`, `museglimmer_ktq` | int | `8` | `1..32` | `RADIANCE_{NEMO,MUSE}_ENGRAM_IO_THREADS` | Tuning | Parallel host worker threads for BPE hashing and `pread`/`mmap` row gather. |
| `engram-sim-qbits` | `nemochonk_ktq`, `museglimmer_ktq` | int | `0` | `0`, `2`, `3`, `4` | `RADIANCE_{NEMO,MUSE}_ENGRAM_SIM_QBITS` | Debug / Test | On-the-fly symmetric `g64` table quantization simulator for FP8 donor tables (`0` exact FP8; must be `0` on native `Q4 g64` tables). |
| `engram-async` | `nemochonk_ktq`, `museglimmer_ktq` | enum | `on` | `off`, `on` | `RADIANCE_{NEMO,MUSE}_ENGRAM_ASYNC` | Supported | Overlap host BPE and table lookup on a background thread while the GPU executes Block 0. |
| `expert-split` | `nemochonk_ktq` | enum | `auto` | `auto`, `experts`, `width` | `RADIANCE_NEMO_WIDTH_SPLIT` | Supported | TP expert sharding mode (`auto` respects `RADIANCE_NEMO_WIDTH_SPLIT`, defaulting to whole `experts` per rank; `width` slices every expert across ranks). |
| `mtp-kv-fp8` | `nemochonk_ktq` | bool | `false` | `false`, `true` | none | Supported | Force the MTP SDSA layer to share the trunk FP8 core KV cache with `--kv-cache-dtype fp8` even when `mtp.dsa.fp8_kv_cache = 0` (trades potential MTP draft acceptance for ~7.4% extra FP8 KV capacity, zero output quality impact). |

## KTQ Kernel Plugin (`ktqi.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQI_MOE_MODE` | `auto` | `auto`, `f16`, `i8`, `dot` | Tuning | Override MoE dispatch backend in `plugins/ktqi/moe.c` (legacy alias: `EXL3I_MOE_MODE`). Prefer YAML `plugin-options: moe-mode:`. |
| `KTQI_MOE_FORM` | auto | `decode`, `prefill` | Tuning | Force MoE decode (`rw=16`) or prefill multi-tile unit form for tests and benchmarks (legacy alias: `EXL3I_MOE_FORM`). |
| `KTQI_MOE_I8_WIDE` | `1` | `0`, `1` | Tuning | Enable wider `rw=64` row tiles for prefill INT8 MoE units (`0` disables). Prefer YAML `plugin-options: moe-i8-wide-mult:`. |
| `KTQI_MOE_BM128_MULT` | `64` (when `i8_wide=1`) | `0..1024` | Tuning | Enable `rw=128` (`BM=128`) prefill INT8 tiles for `down`/`down_gather`/`down_ragged`/`down_ragged_gather` when `K >= 768` and `T >= mult * n_expert` (`0` disables). |
| `KTQI_MOE_UP_RW` | `64` | `64`, `96`, `128` | Tuning | Override MoE prefill `up` / `up_ragged` row tile height in `plugins/ktqi/moe.c` (`64` default; `96` and `128` opt-in). |
| `KTQI_MOE_SHARED_SUH` | `1` | `0`, `1` | Tuning | Auto-detect layer-shared `suh == suh1` across routed experts on INT8 prefill (`0` disables). |
| `KTQI_MOE_H_A8` | `1` | `0`, `1` | Tuning | Fuse compact `a8g128` quantization (`h_rot=3`) into `gate_up`/`up`/`up_ragged` `h_rot=1` epilogue on I8 prefill so `down`/`down_gather`/`down_ragged`/`down_ragged_gather` skips `moe_prep` (`0` opts out to `f16` `h`; decode stays `f16`). Prefer YAML `plugin-options: moe-h-a8:`. |
| `KTQI_MOE_KSN` | unset (auto) | `0`, `1`, `2`, `4`, `8` | Tuning | Force MoE decode K-split slice count (`0` or `1` disables K-split). Prefer YAML `plugin-options: moe-ksn:`. |
| `KTQI_DEC_MIN_BLOCKS`, `KTQI_NARROW_MIN_BLOCKS`, `KTQI_KS_OVERRIDE`, `KTQI_PREP_CHAIN_BLOCKS` | auto | integer | Tuning | Override dense `ktqi` decode/narrow-N K-split thresholds (`ks_slices` tuning) and chained `ktqi_nt_prep` block counts (`plugins/ktqi/`). |

## Shared Architecture Helpers (`common/ktq_arch/`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQ_FUSE_MULTI_GEMM` | `1` | `0`, `1` | Tuning | Enable fused multi-GEMM horizontal projection dispatch (`ktq_fuse.h`, `rad_block_dflash2_ktq.h`). |
| `KTQ_FUSE_NT_PREP`, `KTQ_FUSE_NT_PREP_MIN_T` | `1`, `1` | `0`/`1`, int | Tuning | Enable chained single-read multi-`suh` `ktqi_nt_prep` attention input preparation and minimum token threshold (`ktq_fuse.h`). |
| `KTQ_DFLASH_SHARD_FC_I8` | `1` | `0`, `1` | Tuning | Row-shard int8 (`IQ8R`) `dflash.fc.weight` across TP ranks (`rad_block_dflash2_ktq.h`). |
| `KTQ_FUSE_DFLASH_CONV` | `1` | `0`, `1` | Tuning | Enable fused DFlash2 depthwise conv plus quant/norm kernels (`rad_block_dflash2_ktq.h`). |
| `KTQ_FUSE_QSA_WPT` | `1` | `0`, `1` | Tuning | Enable fused `qsa_work_pool_tail` / `qsa_work_bkey_tail` indexing (`ktq_fuse.h`, `rad_qsa_ktq.h`). |
| `RADIANCE_EXPERTS_WHOLE` | `0` | `0`, `1` | Supported | Keep routed MoE experts unsharded (expert-parallel instead of width-sharded) across TP ranks (`ktqi_moe_bank.h`). |
| `RADIANCE_KTQ_DOWN_GATHER` | `1` | `0`, `1` | Tuning | Toggle fused `moe_ktq_down_gather` prefill down-projection plus scatter-gather (`ktqi_moe_bank.h`). |
| `RADIANCE_DEBUG_ROUTING` | unset | non-empty | Debug / Test | Emit MoE routing diagnostics from `rad_block_moe_q_ktq.h`. |

## Qwen 4 and Ricursive Architecture Plugins (`qwen4_ktq.so`, `ricursive_ktq.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_DF2_REPL` | `1` (`qwen4_ktq` at `world > 1`, `n_embd <= 2048`), `0` (`ricursive_ktq`) | `0`, `1` | Tuning | Replicate DFlash2 drafter projections across TP ranks instead of sharding (`qwen4_ktq.cpp`, `ricursive_ktq.cpp`). |
| `RADIANCE_Q4_F32_ROUTER` | `0` | `0`, `1` | Supported | Opt-in `f32` MoE router logits through top-k in `qwen4_ktq.cpp` (requires `libr4d_qwen4moe.so`). Prefer YAML `plugin-options: f32-router:`. |
| `RADIANCE_Q4_F32_RESID` | `0` | `0`, `1` | Supported | Opt-in `f32` HyperConn residual stream `h` and write gains `inj` in `qwen4_ktq.cpp` (requires `libr4d_qwen4moe.so` and BF16 HyperConn mix weights). Prefer YAML `plugin-options: f32-residual:`. |
| `KTQ_FUSE_HC_JUNCTION` | `1` | `0`, `1` | Tuning | Enable fused HyperConn junction kernels (`libr4d_qwen4moe`) in `qwen4_ktq.cpp`. |
| `RADIANCE_Q4_PREFILL_PIPE` | `0` | `0`, `1` | Tuning | Opt-in two-stream pipelined prefill on `TP2` (`0` keeps `4K` `pass_step` default on `TP2` and pipelined on `TP4`). |
| `RADIANCE_Q4_SP_HC` | `1` | `0`, `1` | Tuning | Enable Sequence-Parallel HyperConn (`SP-HC`) inside `TP2` two-stream pipelined prefill (`0` disables). |
| `RADIANCE_Q4_PREFILL_WREAD` | `1` | `0`, `1` | Tuning | Enable fused `hc_write_read` on non-all-reduce prefill slices (`TP1` and pipelined prefill; `0` disables). |
| `RADIANCE_DEBUG_QSA` | unset | non-empty | Debug / Test | Print QSA block-selection diagnostics from `plugins/qwen4_ktq/rad_qsa.h`. |

## Hy4-Flash Architecture Plugin (`hyv4flash.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_HY4_EXPERTS_WHOLE` | `0` | `0`, `1` | Supported | Hy4-specific alias for `RADIANCE_EXPERTS_WHOLE=1` (`hyv4flash_moe.h`). |
| `RADIANCE_HY4_ENGRAM_EPS` | `f32` (`1.19e-7`) | `f32`, `bf16`, float | Tuning | Override Engram RMSNorm epsilon (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_ENGRAM_AHEAD` | `1` | `0`, `1` | Tuning | Enable Engram host read-ahead prefetching (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_DFLY` | `1` | `0`, `1` | Supported | Enable or disable DFly2 speculative drafter execution (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_DFLY_QTEMP` | unset | float | Tuning | Override DFly2 proposal temperature (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_PREFILL` | auto | `0`, `1` | Tuning | Toggle Hy4 prefill path optimization in `hyv4flash.cpp`. |
| `RADIANCE_HY4_INDEXER` | auto | `0`, `1` | Tuning | Toggle compressed indexer path in `hyv4flash.cpp`. |
| `RADIANCE_HY4_PIPE` | auto | `0`, `1` | Tuning | Toggle pipelined prefill overlap (`hyv4flash.cpp`). |
| `RADIANCE_HY4_PIPE_MIN` | auto | integer | Tuning | Minimum chunk rows to activate pipelined prefill. |
| `RADIANCE_HY4_PIPE_ROWS` | auto | integer | Tuning | Target sub-chunk row size for pipelined prefill. |
| `RADIANCE_HY4_PIPE_LANE` | auto | `0`, `1` | Tuning | Toggle dual-lane AR overlap in pipelined prefill. |
| `RADIANCE_HY4_PIPE_ATTN` | auto | `0`, `1` | Tuning | Toggle attention-side pipelining (read once per step). |
| `RADIANCE_HY4_JUNCTION` | `1` | `0`, `1` | Tuning | Toggle fused `rmsnorm_ihc_junction` on TP2. |
| `RADIANCE_HY4_JUNCTION_TP4` | `1` | `0`, `1` | Tuning | Toggle fused `rmsnorm_ihc_junction` on TP4. |
| `RADIANCE_HY4_CACHE_ROW` | `1` | `0`, `1` | Tuning | Toggle cached row reuse across Hy4 residual junctions. |
| `RADIANCE_HY4_SHARE_CODES` | `1` | `0`, `1` | Tuning | Share quantized `a8g128` activation codes across sibling projections. |
| `RADIANCE_HY4_FUSED_QUANT` | `1` | `0`, `1` | Tuning | Enable fused producer plus `had_quant_act_i8g` kernels. |
| `RADIANCE_HY4_CHAIN_Q8` | `1` | `0`, `1` | Tuning | Chain quantized 8-bit activation steps in `hyv4flash_common.h`. |
| `RADIANCE_HY4_FUSE_GATHER_Q8` | `1` | `0`, `1` | Tuning | Enable fused `moe_gather_inv_i8g` path. |
| `RADIANCE_HY4_FUSE_QPROJ` | `1` | `0`, `1` | Tuning | Fuse `q_nope` and `q_rope` projections into one dual launch (`hyv4flash_common.h`). |
| `RADIANCE_HY4_FUSE_QA_GATE` | `1` | `0`, `1` | Tuning | Fuse `q_a` and `attn_gate` projections (`hyv4flash_common.h`). |
| `RADIANCE_HY4_FUSE_SWIGLU` | `1` | `0`, `1` | Tuning | Fuse clamped SwiGLU with rotated int8 quantizer (`hyv4flash_moe.h`). |
| `RADIANCE_HY4_FUSE_EXPAND_QUANT` | `1` | `0`, `1` | Tuning | Fuse MLA expansion, gate, and `attn_output` int8 quantizer (`hyv4flash_attn.h`). |
| `RADIANCE_HY4_FUSE_JUNCTION_Q` | `1` | `0`, `1` | Tuning | Let iHC junctions write quantized codes directly for downstream consumers (`hyv4flash.cpp`). |
| `RADIANCE_HY4_FUSE_HC_ENTER` | `1` | `0`, `1` | Tuning | Fuse HyperConn stream entry on multi-stream layers (`hyv4flash.cpp`). |
| `RADIANCE_HY4_FUSE_ENGRAM_MULTI` | `1` | `0`, `1` | Tuning | Fuse multi-table Engram lookups (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_FUSE_ENGRAM_GATE_IHC` | `1` | `0`, `1` | Tuning | Fuse Engram gate with iHC residual junction (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_FOLD_QROPE` | `1` | `0`, `1` | Tuning | Fold Q-RoPE into the non-absorbed rotated buffer (`hyv4flash_attn.h`). |
| `RADIANCE_HY4_ROUTER_FUSE` | `1` | `0`, `1` | Tuning | Enable fused router top-k scatter path. |
| `RADIANCE_HY4_SHARED_SIDE` | `1` | `0`, `1` | Tuning | Overlap shared expert with routed MoE side work (`hyv4flash_moe.h`). |
| `RADIANCE_HY4_EXPAND_GATE` | `1` | `0`, `1` | Tuning | Toggle expanded attention gate fusion (`hyv4flash_attn.h`). |
| `RADIANCE_HY4_TAPS` | unset | `0`, `1` | Debug / Test | Enable hidden-state diagnostic taps (`hyv4flash_common.h`). |
| `RADIANCE_HY4_CVEC_TAPS` | unset | `0`, `1` | Debug / Test | Enable control-vector steering taps (`hyv4flash_common.h`). |
| `RADIANCE_HY4_SHAPE_PROBE` | unset | `0`, `1` | Debug / Test | Dump shape-probe diagnostics (`hyv4flash.cpp`). |
| `RADIANCE_HY4_DFLY_SABOTAGE` | unset | `0`, `1` | Debug / Test | Fault-injection test hook for DFly2 rejection handling (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_DFLY_TEST_BREAK` | unset | `0`, `1` | Debug / Test | Fault-injection test hook for DFly2 verification (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_TEST_RING` | unset | non-empty | Debug / Test | Indexer ring-buffer test hook (`hyv4flash_indexer.h`). |

## DeepSeek-V4.1-Flash Architecture Plugin (`deepseek41_ktq.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_DS41_ETP` | `0` | `0`, `1` | Supported | Enable 4-class (`e % 4`) width-sharded `_mod4` expert tensor parallelism across TP8 ranks (`deepseek41_ktq.cpp`). |
| `RADIANCE_DS41_CHAIN` | `0` | `0`, `1` | Tuning | Read by stock `libr4d` to enable chaining on shared DeepSeek-V4.1 kernel rows (`deepseek41_ktq` always sets `RAD_CHAIN_ALWAYS`). |
| `RADIANCE_DS41_GQ`, `RADIANCE_DS41_K1`, `RADIANCE_DS41_SH_FIRST`, `RADIANCE_DS41_ENGRAM_SPLIT`, `RADIANCE_DS41_IDX_SPLIT`, `RADIANCE_DS41_OVERLAP`, `RADIANCE_DS41_E2`, `RADIANCE_DS41_NOFILL`, `RADIANCE_DS41_ROUTER1`, `RADIANCE_DS41_RTAB` | auto | `0`, `1`, int | Tuning | Fine-grained scheduling, Engram split, indexer split, router/route-table, and overlap toggles in `deepseek41_ktq.cpp`. |
| `RADIANCE_DS41_AR8`, `RADIANCE_DS41_AR8_TAIL`, `RADIANCE_DS41_ATTN_PCN`, `RADIANCE_DS41_ARGATHER` | auto | `0`, `1`, int | Tuning | Optional 8-rank collective fusion toggles for companion kernel plugins. |
| `RADIANCE_DS41_DSPARK_WALK_FORM` | `1` (rank `<= 256`), `0` (rank `> 256`) | `0`, `1` | Tuning | Select DSpark Markov walk kernel layout (`0` direct per-thread loads, `1` coalesced LDS staging in `libr4d_deepseek41` / `libr4d`). |

## NemoChonk-Nano Architecture and Delta Kernels (`nemochonk_ktq.so`, `libr4d_nemochonk.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_NEMO_MOE_PASS_ROWS` | `4096` | integer | Tuning | Cap routed MoE prefill pass rows per chunk in `nemochonk_ktq.cpp`. |
| `RADIANCE_NEMO_PREFILL_OVERLAP` | `1` | `0`, `1` | Supported | Enable lane-1 prefill overlap of wide-residual and latent ARs with shared FFN on TP2/TP4/TP8 (`0` disables for A/B; auto-enables `no_router_row_split` so `GlmRouter` stays collective-free on lane 0). |
| `RADIANCE_NEMO_MXFP4_DECODE`, `RADIANCE_NEMO_MXFP4_PF_FUSED_UP`, `RADIANCE_NEMO_MXFP4_ZSKIP`, `RADIANCE_NEMO_MXFP4_WGS`, `RADIANCE_NEMO_MX_MAX_ACT`, `RADIANCE_NEMO_MX_MAX_SLOTS` | auto | `0`, `1`, int | Tuning | Control MXFP4 decode fast path, ReLU^2 zero-skip (`zskip`), workgroup count, fused prefill `up`, active-row WMMA cutoff, and routed slot cap (`1024` default for `c=8`, `rad_block_moe_q_ktq.h`, `libr4d_nemochonk`). |
| `RADIANCE_NEMO_GDP_FUSED22`, `RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS`, `RADIANCE_NEMO_GDP_FUSED22_VSPLIT`, `RADIANCE_NEMO_GDP_VS`, `RADIANCE_NEMO_GDP_CHUNK_GVS`, `RADIANCE_NEMO_GDP_FUSE_REPLAY`, `RADIANCE_NEMO_ROUTER_W128` | auto | `0`, `1`, int, `auto` | Tuning | Toggle fused 22-operand GDP update (plus sequence threshold), Flash-422B `fused22` V-split (`1` default = `VS=4`, `0` disables), explicit `VS` (`1`/`4`/`8`), `nemo_gdp_chunk` `GVS` (`16` default, `8`, `auto`), replay fusion, and `w128` sigmoid router (`rad_block_gdp.h`, `libr4d_nemochonk`). |
| `RADIANCE_NEMO_AR_SLOT_MIB`, `RADIANCE_NEMO_WHT6_MAX_BLKS`, `RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS` | `10`, `64`, `8` | integer | Tuning | Configure N-rank P2P scratch slot cap in MiB (`1..64`, `10` = 1-chunk 4K WHT6 on TP4), non-overlapped WHT6 block cap (`1..64`, clamped by GPU co-residency), and overlap=1 WHT6 block cap (`4..16`; TP2 `1..32`, where the latent all-reduce defaults to `32`) in `libr4d_nemochonk`. |
| `RADIANCE_NEMO_SDSA_DENSE_BYPASS`, `RADIANCE_NEMO_SDSA_FUSED`, `RADIANCE_NEMO_FUSE_SDSA_PREP`, `RADIANCE_NEMO_SDSA_FUSED_OQ`, `RADIANCE_NEMO_SDSA_STOCK_PF`, `RADIANCE_NEMO_SDSA_L3_MB`, `RADIANCE_NEMO_SDSA_ROW_SHARD` | auto | `0`, `1`, int | Tuning | Toggle SDSA sparse-attention fusions, dense bypass, fused `o_q` quantizer, opt-in stock `v2.11.0` prefill MQA, 64 MiB MALL score slicing (`L3_MB`), and TP2/TP4/TP8 SDSA row sharding (`rad_block_sdsa.h`). |
| `RADIANCE_NEMO_SHARD_DSA` | `1` | `0`, `1` | Tuning | Shard SDSA indexer scoring (`dsa_token_score`) and top-k selection (`dsa_token_select`) to each TP rank's local query rows `[r0, r0 + rn)` whenever TP query-row sharding is active (`0` disables for A/B, `rad_block_sdsa.h`). |
| `RADIANCE_NEMO_SHARD_SHARED`, `RADIANCE_NEMO_FUSE_LAT_GATHER_AR`, `RADIANCE_NEMO_SIDE_SHARED`, `RADIANCE_NEMO_SHARD_FC2`, `RADIANCE_NEMO_WIDTH_SPLIT`, `RADIANCE_NEMO_MTP_WIDTH_SPLIT`, `RADIANCE_NEMO_FUSE_AR_READ`, `RADIANCE_NEMO_PACK_AR3840`, `RADIANCE_NEMO_FUSE_FC1_QFP8`, `RADIANCE_NEMO_FUSE_UP_RELU2` | auto | `0`, `1` | Tuning | Toggle latent MoE sharding, shared-expert overlap, width splitting, wide-residual AR-read fusion, packed 3840 AR, and `all-g128` prefill fusions (`rad_block_latent_moe_ktq.h`, `rad_block_wide_resid.h`). |
| `RADIANCE_NEMO_MQA_H32_BQ1`, `RADIANCE_NEMO_MQA_H16_BQ2`, `RADIANCE_NEMO_MQA_PAIR_OQ` | `1`, `0`, `1` | `0`, `1` | Tuning | Toggle `H=32` barrier-free `16 KiB` LDS `BQ=1` sparse MQA prefill (`0` falls back to split-D `BQ=2`), opt-in `H=16` `BQ=2`, and stock `mqa_attn_sparse` fused `o_q` claim (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_I8KPAR2`, `RADIANCE_NEMO_I8KPAR2_EXT`, `RADIANCE_NEMO_I8KPAR2_IQ8R`, `RADIANCE_NEMO_I8KPAR2_CHAIN`, `RADIANCE_NEMO_I8KPAR2_PRELOAD`, `RADIANCE_NEMO_KPAR2_BLOCKS`, `RADIANCE_NEMO_KPAR2_KW` | auto | `0`, `1`, int | Tuning | Toggle `kpar2` (`M <= 32`), `kpar2_ext` (`M <= 16`), opt-in IQ8R `g=256` claims, chaining, pre-wait weight preload, grid blocks (`64`/`128`), and K-wave split override (`2`/`3`/`4`/`6`; `ngrp=22` auto-picks `KW=2`) in `libr4d_nemochonk`. |
| `RADIANCE_NEMO_MTP_FUSE`, `RADIANCE_NEMO_MTP_AR_FUSE`, `RADIANCE_NEMO_MTP_SHARD_EH`, `RADIANCE_MTP_RERANK` | auto | `0`, `1` | Tuning | Toggle coupled 2-bit MTP fusions, sharded `eh_proj` (`0` default), and MTP logit rerank (`rad_block_ml5_mtp.h`). |

## Muse Glimmer Architecture and Delta Kernels (`museglimmer_ktq.so`, `libr4d_museglimmer.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_MUSE_FUSE_QK_KV` | `1` | `0`, `1` | Tuning | Enable fused wave-packed `muse_qk_norm_rope_kv` (weightless Q/K RMSNorm + optional NeoX RoPE + KV store) via `libr4d_museglimmer.so` (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_ROPE_TABLE` | `1` | `0`, `1` | Tuning | Precompute NeoX RoPE sin/cos lookup table (`muse_rope_table`) instead of per-layer trig evaluation (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_ATTN_GATE` | `1` | `0`, `1` | Tuning | Fuse attention output sigmoid gate directly into chained `libr4d_museglimmer` split-KV / WMMA `GQA=16` attention (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_ELEM` | `1` | `0`, `1` | Tuning | Enable fused `muse_sigmoid_mul`, `muse_post_norm_add`, and `muse_sandwich_norm` elementwise/norm kernels (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_AR_SW` | `1` | `0`, `1` | Tuning | Enable fused TP2 128-bit `muse_ar_post_norm_add` and `muse_ar_sandwich_norm` collectives (`p2p: on` and `p2p: off` host-mailbox twins, `M <= 64`). |
| `RADIANCE_MUSE_FUSE_LOGITS_CAP` | `1` | `0`, `1` | Tuning | Enable chained fused persistent-WMMA logits plus tanh softcap kernel (`muse_logits_softcap`). |
| `RADIANCE_MUSE_FVA3` | `1` | `0`, `1` | Tuning | Enable KV-only first-verify fast path (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_PREFILL_PIPE` | `1` | `0`, `1` | Tuning | Enable 2-lane TP prefill overlap on exact wire (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_DFLASH_PREFETCH` | `12 MiB` | bytes | Tuning | Set DFlash-2 weight prefetch budget on `museglimmer_ktq`. |
| `RADIANCE_MUSE_DRAFT_TREE` | `0` | `0`, `1` | Supported | Opt-in lossless 16-node DFlash-2 tree verification (`RadArchProbe::tree_pays = 1`, `museglimmer_ktq.cpp`). |
| `R4D_MUSE_ATTN_WMMA`, `R4D_MUSE_ATTN_BUDGET` | `1`, auto | `0`/`1`, int | Tuning | Toggle RDNA 4 `v_wmma_f32_16x16x16` GQA=16 attention and split-KV workgroup budget in `libr4d_museglimmer.so`. |

## RDNA 4 Delta Kernel Plugins (`libr4d_bailing`, `libr4d_deepseek41`, `libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_ricursive`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `R4D_AR_MAX_BLOCKS` | auto | integer | Tuning | Cap workgroup blocks used by `libr4d_hy4flash` (`r4d_ar_entry.hip`) and `libr4d_deepseek41` (`r4d_ar8_mhc.hip`) all-reduce kernels. |
| `RADIANCE_CHAIN_UNBOUNDED` | `1` | `0`, `1` | Tuning | Lift legacy 384-wave AQL `chain_room()` grid caps across `ktqi` and `libr4d_*` delta kernel plugins (default `1` on Radiance `v2.12.0`+; set `0` to restore the 384-wave cap). |
| `RADIANCE_R4D_CHAIN_SKIP` | unset | non-empty | Debug / Test | Disable kernel chaining export in `libr4d_qwen4_prefill` and `libr4d_deepseek41` for A/B debugging (`r4d_rows.cpp`). |
| `RAD_R4D_TRACE` | `0` | `0`, `1` | Debug / Test | Trace delta kernel dispatches across `libr4d_*` delta kernel plugins (`r4d_args.h`). |

## See Also

- [docs/BUILD.md](BUILD.md): Build options, CMake toggles, and GPU gate usage.
- [docs/GLOSSARY.md](GLOSSARY.md): Definitions of KTQ and Radiance terms.
