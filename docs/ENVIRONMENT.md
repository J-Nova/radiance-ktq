# Runtime and Tuning Environment Variables

This document lists all runtime, tuning, and diagnostic environment variables read by `radiance-ktq` plugins.
Normal serving does not require setting any tuning variable; every option defaults to the validated production path.

For standard engine loader variables (`RADIANCE_HOME`, `RADIANCE_KERNELS`, `ROCR_VISIBLE_DEVICES`), see [docs/BUILD.md](BUILD.md) and upstream [Radiance](https://codeberg.org/StillDeadcode/radiance).

## Stability Legend

- **Supported:** Stable user-facing or operational toggle.
- **Tuning:** Internal performance override for benchmarking or A/B sweeps; defaults are chosen automatically per model and hardware.
- **Debug / Test:** Diagnostic or fault-injection hook for tests and development; never enable in production.

## KTQ Kernel Plugin (`ktqi.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQI_MOE_MODE` | `auto` | `auto`, `f16`, `i8`, `dot` | Tuning | Override MoE dispatch backend in `plugins/ktqi/moe.c` (legacy alias: `EXL3I_MOE_MODE`). |
| `KTQI_MOE_FORM` | auto | `a8g128`, `bf16` | Tuning | Override MoE input activation form (legacy alias: `EXL3I_MOE_FORM`). |
| `KTQI_MOE_I8_WIDE` | `1` | `0`, `1` | Tuning | Enable wider row tiles for prefill INT8 MoE units (`moe_i8_pass`). |
| `KTQI_MOE_H_A8` | `0` | `0`, `1` | Debug / Test | Benchmark-only opt-in: fuse `h` activation quantization into the `gate_up`/`up` epilogue so `down` skips `moe_prep` in INT8 and `AUTO`/`dot_run` MoE modes with `h_rot=1`. Process-coupled and off-contract for `f16` `h` consumers; not supported for serving. |
| `KTQI_MOE_KSN` | unset (auto) | `0`, `1`, `2`, `4` | Tuning | Force MoE decode K-split slice count (`0` or `1` disables K-split). |

## Shared Architecture Helpers (`common/ktq_arch/`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQ_FUSE_MULTI_GEMM` | `1` | `0`, `1` | Tuning | Enable fused multi-GEMM horizontal projection dispatch (`ktq_fuse.h`, `rad_block_dflash2_ktq.h`). |
| `RADIANCE_EXPERTS_WHOLE` | `0` | `0`, `1` | Supported | Keep routed MoE experts unsharded (expert-parallel instead of width-sharded) across TP ranks (`ktqi_moe_bank.h`). |
| `RADIANCE_DEBUG_ROUTING` | unset | non-empty | Debug / Test | Emit MoE routing diagnostics from `rad_block_moe_q_ktq.h`. |

## Experimental Pipeline Parallelism (`PP2xTP2`, `common/ktq_arch/rad_pipe_relay.h`)

These variables configure experimental 2-stage pipeline parallelism (`PP2xTP2`) across `qwen4_ktq.so`, `gemma4_ktq.so`, `ricursive_ktq.so`, and the `hugypufy/radiance` (`pp2xtp2` branch) core build. Stock Radiance `v2.6.0` ignores `RADIANCE_PIPE_STAGE`; leave `RADIANCE_PIPE_STAGE` unset for standard single-process serving. See [docs/PP2XTP2.md](PP2XTP2.md) for setup and caveats.

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_PIPE_STAGE` | unset | `0/2`, `1/2` (`start:end` test-only) | Tuning | Select pipeline stage (`0/2` producer, `1/2` consumer) in `rad_pipe_relay.h` and `pp2xtp2` core `Engine::pipe_role()`. Live serving requires `s/S` (`0/2`, `1/2`). |
| `RADIANCE_PIPE_SHM` | `/dev/shm/radiance-pipe` | file path | Tuning | Shared memory mmap base path for `PipeRelay` hidden states (`<path>`) and `pp2xtp2` core `PipeTokens` (`<path>.tok`). |
| `RADIANCE_PIPE_RING` | `4` | `2..16` | Tuning | Ring buffer slot depth in `PipeRelay` (`rad_pipe_relay.h`). |
| `RADIANCE_PIPE_SYNC` | `0` | `0`, `1` | Tuning | Disable pinned host-memory staging and helper thread in `PipeRelay`, copying synchronously on the step stream. |
| `RADIANCE_PIPE_DEBUG` | `0` | `0`, `1` | Debug / Test | Emit `PP pipe:` stage transfer timing logs to `stderr` (`rad_pipe_relay.h` and `pp2xtp2` core). |

## Qwen 4 Architecture Plugin (`qwen4_ktq.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_DF2_REPL` | `0` | `0`, `1` | Tuning | Replicate DFlash2 drafter projections across TP ranks instead of sharding (`qwen4_ktq.cpp`). |
| `KTQ_FUSE_HC_JUNCTION` | `1` | `0`, `1` | Tuning | Enable fused HyperConn junction kernels (`libr4d_qwen4moe`) in `qwen4_ktq.cpp`. |

## Hy4-Flash Architecture Plugin (`hyv4flash.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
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
| `RADIANCE_HY4_FUSED_QUANT` | `1` | `0`, `1` | Tuning | Enable fused producer + `had_quant_act_i8g` kernels. |
| `RADIANCE_HY4_CHAIN_Q8` | `1` | `0`, `1` | Tuning | Chain quantized 8-bit activation steps in `hyv4flash_common.h`. |
| `RADIANCE_HY4_FUSE_GATHER_Q8` | `1` | `0`, `1` | Tuning | Enable fused `moe_gather_inv_i8g` path. |
| `RADIANCE_HY4_ROUTER_FUSE` | `1` | `0`, `1` | Tuning | Enable fused router top-k scatter path. |
| `RADIANCE_HY4_SHARED_SIDE` | `1` | `0`, `1` | Tuning | Overlap shared expert with routed MoE side work (`hyv4flash_moe.h`). |
| `RADIANCE_HY4_EXPAND_GATE` | `1` | `0`, `1` | Tuning | Toggle expanded attention gate fusion (`hyv4flash_attn.h`). |
| `RADIANCE_HY4_ENGRAM_AHEAD` | `1` | `0`, `1` | Tuning | Enable Engram host read-ahead prefetching (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_ENGRAM_EPS` | model default | float | Tuning | Override Engram RMSNorm epsilon (`hyv4flash_engram.h`). |
| `RADIANCE_HY4_DFLY` | `1` | `0`, `1` | Supported | Enable or disable DFly2 speculative drafter execution (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_DFLY_QTEMP` | unset | float | Tuning | Override DFly2 proposal temperature (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_TAPS` | unset | `0`, `1` | Debug / Test | Enable hidden-state diagnostic taps (`hyv4flash_common.h`). |
| `RADIANCE_HY4_CVEC_TAPS` | unset | `0`, `1` | Debug / Test | Enable control-vector steering taps (`hyv4flash_common.h`). |
| `RADIANCE_HY4_SHAPE_PROBE` | unset | `0`, `1` | Debug / Test | Dump shape-probe diagnostics (`hyv4flash.cpp`). |
| `RADIANCE_HY4_DFLY_SABOTAGE` | unset | `0`, `1` | Debug / Test | Fault-injection test hook for DFly2 rejection handling (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_DFLY_TEST_BREAK` | unset | `0`, `1` | Debug / Test | Fault-injection test hook for DFly2 verification (`hyv4flash_dfly.h`). |
| `RADIANCE_HY4_TEST_RING` | unset | non-empty | Debug / Test | Indexer ring-buffer test hook (`hyv4flash_indexer.h`). |

## RDNA 4 Delta Kernel Plugins (`libr4d_hy4flash.so`, `libr4d_qwen4moe.so`, `libr4d_ricursive.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `R4D_NT_WEIGHTS` | `0` | `0`, `1` | Tuning | Toggle nontemporal weight load hints in `libr4d_hy4flash` (`r4d_common.h`). |
| `R4D_AR_MAX_BLOCKS` | auto | integer | Tuning | Cap workgroup blocks used by `libr4d_hy4flash` all-reduce (`r4d_ar_entry.hip`). |
| `R4D_GEMMCFG` | unset | non-empty | Debug / Test | Print selected GEMM kernel configurations in `libr4d_hy4flash` (`r4d_gemm_args.h`). |
| `RAD_R4D_TRACE` | `0` | `0`, `1` | Debug / Test | Trace delta kernel dispatches across `libr4d_hy4flash`, `libr4d_qwen4moe`, and `libr4d_ricursive`. |

## See Also

- [docs/BUILD.md](BUILD.md): Build options, CMake toggles, and GPU gate usage.
- [docs/GLOSSARY.md](GLOSSARY.md): Definitions of KTQ and Radiance terms.
- [docs/PERFORMANCE.md](PERFORMANCE.md): Measured tuning notes and kernel pass history.
- [docs/PP2XTP2.md](PP2XTP2.md): Experimental `PP2xTP2` setup, launch topology, and caveats.
