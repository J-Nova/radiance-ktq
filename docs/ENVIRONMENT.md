# Runtime Plugin Options and Environment Variables

This document lists all ABI 50 YAML `plugin-options:` and runtime, tuning, and diagnostic environment variables read by `radiance-ktq` plugins.
Normal serving does not require setting any tuning variable; every option defaults to the validated production path.

For standard engine loader variables (`RADIANCE_HOME`, `RADIANCE_KERNELS`, `ROCR_VISIBLE_DEVICES`), see [docs/BUILD.md](BUILD.md) and upstream [Radiance](https://codeberg.org/StillDeadcode/radiance).

## Stability Legend

- **Supported:** Stable user-facing or operational toggle.
- **Tuning:** Internal performance override for benchmarking or A/B sweeps; defaults are chosen automatically per model and hardware.
- **Debug / Test:** Diagnostic or fault-injection hook for tests and development; never enable in production.

## ABI 50 Per-Model Plugin Options (`plugin-options:` in `ktqi.so`)

Radiance `v2.9.0` (Plugin ABI 50) supports per-model plugin options in YAML (`plugin-options:`). `ktqi.so` exports four MoE options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/ktqi/rows.c`). Leaving an option at `auto` falls back to its environment variable.

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `moe-mode` | enum | `auto` | `auto`, `f16`, `dot`, `i8` | `KTQI_MOE_MODE` | Tuning | Override MoE matmul backend (`auto` uses `moe_auto_pick`). |
| `moe-h-a8` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_H_A8` | Debug / Test | Experimental opt-in: fuse compact `a8g128` quantization into `gate_up`/`up` `h_rot=1` epilogue so `down`/`down_gather` skips `moe_prep` when producer resolves to `AUTO` or `I8`. Off-contract for `f16` consumers of `h`. |
| `moe-i8-wide-mult` | int | `16` | `0..1024` | `KTQI_MOE_I8_WIDE` | Tuning | Enable wide `rw=64` prefill `I8` tiles at `T >= mult * n_expert` (`0` disables). |
| `moe-ksn` | enum | `auto` | `auto`, `1`, `2`, `4`, `8` | `KTQI_MOE_KSN` | Tuning | Force MoE decode K-split slice count (`1` disables K-split). |

## ABI 50 Per-Model Plugin Options (`plugin-options:` in `qwen4_ktq.so`)

`qwen4_ktq.so` exports per-model architecture options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/qwen4_ktq/qwen4_ktq_plugin.cpp`). Leaving an option at `auto` falls back to its environment variable (off by default).

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `f32-router` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_ROUTER` | Supported | Keep MoE router logits in `f32` through top-k (requires `libr4d_qwen4moe.so`; uses stock `gemm_nt_f32` plus `router_*_f32` kernels; off by default). |
| `f32-residual` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_RESID` | Supported | Keep the wide HyperConn residual stream `h` and write gains `inj` in `f32` (requires `libr4d_qwen4moe.so` and BF16 HyperConn mix weights; deterministic `M`-independent prefill; compatible with PLE, DFlash2, and native MTP; off by default). |

## KTQ Kernel Plugin (`ktqi.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQI_MOE_MODE` | `auto` | `auto`, `f16`, `i8`, `dot` | Tuning | Override MoE dispatch backend in `plugins/ktqi/moe.c` (legacy alias: `EXL3I_MOE_MODE`). Prefer YAML `plugin-options: moe-mode:`. |
| `KTQI_MOE_FORM` | auto | `decode`, `prefill` | Tuning | Force MoE decode (`rw=16`) or prefill multi-tile unit form for tests and benchmarks (legacy alias: `EXL3I_MOE_FORM`). |
| `KTQI_MOE_I8_WIDE` | `1` | `0`, `1` | Tuning | Enable wider `rw=64` row tiles for prefill INT8 MoE units (`0` disables). Prefer YAML `plugin-options: moe-i8-wide-mult:`. |
| `KTQI_MOE_H_A8` | `0` | `0`, `1` | Debug / Test | Experimental opt-in: fuse compact `a8g128` quantization into `gate_up`/`up` `h_rot=1` epilogue so `down`/`down_gather` skips `moe_prep` in `AUTO`/`I8` modes. Prefer YAML `plugin-options: moe-h-a8:`. |
| `KTQI_MOE_KSN` | unset (auto) | `0`, `1`, `2`, `4`, `8` | Tuning | Force MoE decode K-split slice count (`0` or `1` disables K-split). Prefer YAML `plugin-options: moe-ksn:`. |

## Shared Architecture Helpers (`common/ktq_arch/`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQ_FUSE_MULTI_GEMM` | `1` | `0`, `1` | Tuning | Enable fused multi-GEMM horizontal projection dispatch (`ktq_fuse.h`, `rad_block_dflash2_ktq.h`). |
| `KTQ_FUSE_DFLASH_CONV` | `1` | `0`, `1` | Tuning | Enable fused DFlash2 depthwise conv plus quant/norm kernels (`rad_block_dflash2_ktq.h`). |
| `KTQ_FUSE_QSA_WPT` | `1` | `0`, `1` | Tuning | Enable fused `qsa_work_pool_tail` / `qsa_work_bkey_tail` indexing (`ktq_fuse.h`, `rad_qsa_ktq.h`). |
| `RADIANCE_EXPERTS_WHOLE` | `0` | `0`, `1` | Supported | Keep routed MoE experts unsharded (expert-parallel instead of width-sharded) across TP ranks (`ktqi_moe_bank.h`). |
| `RADIANCE_KTQ_DOWN_GATHER` | `1` | `0`, `1` | Tuning | Toggle fused `moe_ktq_down_gather` prefill down-projection plus scatter-gather (`ktqi_moe_bank.h`). |
| `RADIANCE_DEBUG_ROUTING` | unset | non-empty | Debug / Test | Emit MoE routing diagnostics from `rad_block_moe_q_ktq.h`. |

## Experimental Pipeline Parallelism (`PP2xTP2`, `common/ktq_arch/rad_pipe_relay.h`)

These variables configure opt-in 2-stage pipeline parallelism (`PP2xTP2`) across `qwen4_ktq.so`, `gemma4_ktq.so`, `bailing_ktq.so`, and `ricursive_ktq.so` when paired with the patched `hugypufy/radiance` (`pp2xtp2`) core build. `PP2xTP2` is strictly opt-in: plugins require BOTH a build with `-DKTQ_ENABLE_PP2XTP2=ON` (default) AND `RADIANCE_KTQ_PP2XTP2=1` in the environment alongside `RADIANCE_PIPE_STAGE`. Leave both variables unset for standard stock Radiance `v2.9.0` serving (zero overhead). See [docs/PP2XTP2.md](PP2XTP2.md) for setup and caveats.

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_KTQ_PP2XTP2` | `0` (unset) | `0`, `1` | Experimental | Required runtime opt-in gate for `PP2xTP2`. When unset or not `1`, setting `RADIANCE_PIPE_STAGE` returns `RAD_E_UNSUPPORTED`. |
| `RADIANCE_PIPE_STAGE` | unset | `0/2`, `1/2` (`start:end` test-only) | Experimental | Select pipeline stage (`0/2` producer, `1/2` consumer) in `rad_pipe_relay.h` and `pp2xtp2` core `Engine::pipe_role()`. Live serving requires `s/S` (`0/2`, `1/2`). |
| `RADIANCE_PIPE_SHM` | `/dev/shm/radiance-pipe` | file path | Experimental | Shared memory mmap base path for `PipeRelay` hidden states (`<path>`) and `pp2xtp2` core `PipeTokens` (`<path>.tok`). |
| `RADIANCE_PIPE_RING` | `4` | `2..16` | Experimental | Ring buffer slot depth in `PipeRelay` (`rad_pipe_relay.h`). |
| `RADIANCE_PIPE_SYNC` | `0` | `0`, `1` | Experimental | Disable pinned host-memory staging and helper thread in `PipeRelay`, copying synchronously on the step stream. |
| `RADIANCE_PIPE_DEBUG` | `0` | `0`, `1` | Debug / Test | Emit `PP pipe:` stage transfer timing logs to `stderr` (`rad_pipe_relay.h` and `pp2xtp2` core). |

## Qwen 4 and Ricursive Architecture Plugins (`qwen4_ktq.so`, `ricursive_ktq.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_DF2_REPL` | `1` (`qwen4_ktq` at `world > 1`, `n_embd <= 2048`), `0` (`ricursive_ktq`) | `0`, `1` | Tuning | Replicate DFlash2 drafter projections across TP ranks instead of sharding (`qwen4_ktq.cpp`, `ricursive_ktq.cpp`). |
| `RADIANCE_Q4_F32_ROUTER` | `0` | `0`, `1` | Supported | Opt-in `f32` MoE router logits through top-k in `qwen4_ktq.cpp` (requires `libr4d_qwen4moe.so`). Prefer YAML `plugin-options: f32-router:`. |
| `RADIANCE_Q4_F32_RESID` | `0` | `0`, `1` | Supported | Opt-in `f32` HyperConn residual stream `h` and write gains `inj` in `qwen4_ktq.cpp` (requires `libr4d_qwen4moe.so` and BF16 HyperConn mix weights). Prefer YAML `plugin-options: f32-residual:`. |
| `KTQ_FUSE_HC_JUNCTION` | `1` | `0`, `1` | Tuning | Enable fused HyperConn junction kernels (`libr4d_qwen4moe`) in `qwen4_ktq.cpp`. |
| `RADIANCE_Q4_PREFILL_PIPE` | `0` | `0`, `1` | Tuning | Opt-in two-stream pipelined prefill on `TP2` and `PP2xTP2` stages (`0` keeps `4K` `pass_step` default on `TP2` and pipelined on `TP4`). |
| `RADIANCE_Q4_SP_HC` | `1` | `0`, `1` | Tuning | Enable Sequence-Parallel HyperConn (`SP-HC`) inside `TP2`/`PP2xTP2` two-stream pipelined prefill (`0` disables). |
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
| `RADIANCE_DS41_CHAIN` | `0` | `0`, `1`, `2` | Tuning | Set `RadArchProbe::chain_pays` (`1` = spec-only, `2` = always) for DeepSeek-V4.1-Flash. |
| `RADIANCE_DS41_GQ`, `RADIANCE_DS41_K1`, `RADIANCE_DS41_SH_FIRST`, `RADIANCE_DS41_ENGRAM_AHEAD`, `RADIANCE_DS41_ENGRAM_SPLIT`, `RADIANCE_DS41_IDX_SPLIT`, `RADIANCE_DS41_OVERLAP`, `RADIANCE_DS41_E2`, `RADIANCE_DS41_NOFILL`, `RADIANCE_DS41_ROUTER1`, `RADIANCE_DS41_RTAB` | auto | `0`, `1` | Tuning | Fine-grained scheduling, Engram prefetch/split, indexer split, router/route-table, and overlap toggles in `deepseek41_ktq.cpp`. |
| `RADIANCE_DS41_AR8`, `RADIANCE_DS41_AR8_TAIL`, `RADIANCE_DS41_ATTN_PCN`, `RADIANCE_DS41_ARGATHER`, `RADIANCE_DS41_AR_PCN3`, `RADIANCE_DS41_STEP_TRIM` | auto | `0`, `1`, int | Tuning | Optional 8-rank collective fusion and debug step-trim hooks for companion kernel plugins. |

## RDNA 4 Delta Kernel Plugins (`libr4d_bailing`, `libr4d_hy4flash`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_ricursive`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `R4D_AR_MAX_BLOCKS` | auto | integer | Tuning | Cap workgroup blocks used by `libr4d_hy4flash` all-reduce (`r4d_ar_entry.hip`). |
| `RAD_R4D_TRACE` | `0` | `0`, `1` | Debug / Test | Trace delta kernel dispatches across `libr4d_*` delta kernel plugins (`r4d_args.h`). |

## See Also

- [docs/BUILD.md](BUILD.md): Build options, CMake toggles, and GPU gate usage.
- [docs/GLOSSARY.md](GLOSSARY.md): Definitions of KTQ and Radiance terms.
- [docs/PP2XTP2.md](PP2XTP2.md): Experimental `PP2xTP2` setup, launch topology, and caveats.
