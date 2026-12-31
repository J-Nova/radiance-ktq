# Runtime Plugin Options and Environment Variables

This document lists all Plugin ABI 54 YAML `plugin-options:` and runtime, tuning, and diagnostic environment variables read by `radiance-ktq` plugins.
Normal serving does not require setting any tuning variable; every option defaults to the validated production path.

For standard engine loader variables (`RADIANCE_HOME`, `RADIANCE_KERNELS`, `ROCR_VISIBLE_DEVICES`), see [docs/BUILD.md](BUILD.md) and upstream [Radiance](https://git.stilldeadco.de/radiance/radiance-ro).

## Stability Legend

- **Supported:** Stable user-facing or operational toggle.
- **Tuning:** Internal performance override for benchmarking or A/B sweeps; defaults are chosen automatically per model and hardware.
- **Debug / Test:** Diagnostic or fault-injection hook for tests and development; never enable in production.

## Plugin ABI 54 Per-Model Options (`plugin-options:` in `ktqi.so`)

Radiance `v2.14.0` (Plugin ABI 54) supports per-model plugin options in YAML (`plugin-options:`). `ktqi.so` exports five MoE options and one for packed n-gram tables (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/ktqi/rows.c`). Leaving an option at `auto` falls back to its environment variable.

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `moe-mode` | enum | `auto` | `auto`, `f16`, `dot`, `i8` | `KTQI_MOE_MODE` | Tuning | Override MoE matmul backend (`auto` uses `moe_auto_pick`). |
| `moe-h-a8` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_H_A8` | Tuning | Fuse compact `a8g128` quantization into I8 prefill `gate_up`/`up`/`up_ragged` epilogues to skip `moe_prep` (decode stays `f16`). |
| `moe-i8-wide-mult` | int | `16` | `0..1024` | `KTQI_MOE_I8_WIDE` | Tuning | Enable wide `rw=64` prefill I8 tiles at `T >= mult * n_expert` (`0` disables). |
| `moe-ksn` | enum | `auto` | `auto`, `1`, `2`, `4`, `8` | `KTQI_MOE_KSN` | Tuning | Force MoE decode K-split slice count (`1` disables K-split). |
| `moe-shared-suh` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_SHARED_SUH` | Tuning | Auto-detect layer-shared `suh == suh1` across routed experts on MoE I8 prefill. |
| `engram-placement` | enum | `auto` | `auto`, `disk`, `ram` | `RADIANCE_KTQ_EBLOCK_PLACEMENT` | Supported | Serve `ktq_eblock` tables from `disk` (default) or pin in `ram` (`ngram-placement` does not apply to these tables). |

## Plugin ABI 54 Per-Model Options (`plugin-options:` in `qwen4_ktq.so`)

`qwen4_ktq.so` exports three per-model options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/qwen4_ktq/qwen4_ktq_plugin.cpp`). Leaving an option at `auto` falls back to its environment variable.

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `f32-router` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_ROUTER` | Supported | Keep MoE router logits in `f32` through top-k (requires `libr4d_qwen4moe.so`; off by default). |
| `f32-residual` | enum | `auto` | `auto`, `on`, `off` | `RADIANCE_Q4_F32_RESID` | Supported | Keep HyperConn residual stream `h` and write gains in `f32` (requires `libr4d_qwen4moe.so`; off by default). |
| `mtp-draft-head-q2` | enum | `on` | `auto`, `on`, `off` | none | Supported | Control 2-bit MTP draft head (`on` uses it when present, `auto` skips when unreranked at `world > 1`, `off` uses `lm_head`). |

## Plugin ABI 54 Per-Model Options (`plugin-options:` in `nemochonk_ktq.so`)

`nemochonk_ktq.so` exports five per-model options (`rad_plugin_option_count` / `rad_plugin_option_at` in `plugins/nemochonk_ktq/nemochonk_ktq.cpp`).

| Option | Type | Default | Values | Env Fallback | Stability | Description |
|---|---|---|---|---|---|---|
| `expert-split` | enum | `auto` | `auto`, `experts`, `width` | `RADIANCE_NEMO_WIDTH_SPLIT` | Supported | TP expert sharding (`auto` uses `RADIANCE_NEMO_WIDTH_SPLIT`, defaulting to `experts` per rank; `width` slices experts across ranks). |
| `mtp-kv-fp8` | bool | `false` | `false`, `true` | none | Supported | Force the MTP SDSA layer to share the trunk FP8 KV cache even when `mtp.dsa.fp8_kv_cache = 0`. |
| `mtp-draft-head-q2` | enum | `on` | `auto`, `on`, `off` | none | Supported | Control 2-bit MTP draft head (`on` uses it when present, `auto` skips when unreranked without vocab sharding, `off` uses `lm_head`). |
| `draft-vocab` | string | `""` | file path | none | Supported | Path to a token-ID file (most frequent first) for MTP shortlist drafting. |
| `draft-vocab-rows` | int | `49152` | integer | none | Supported | Number of leading IDs from `draft-vocab` that the MTP head drafts over, split evenly across ranks. |

## KTQ Kernel Plugin (`ktqi.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQI_MOE_MODE` | `auto` | `auto`, `f16`, `i8`, `dot` | Tuning | Override MoE dispatch backend in `plugins/ktqi/moe.c` (legacy alias: `EXL3I_MOE_MODE`). Prefer YAML `plugin-options: moe-mode:`. |
| `KTQI_MOE_FORM` | `auto` | `decode`, `prefill` | Tuning | Force MoE decode (`rw=16`) or prefill unit form for tests and benchmarks (legacy alias: `EXL3I_MOE_FORM`). |
| `KTQI_MOE_I8_WIDE` | `1` | `0`, `1` | Tuning | Enable wider `rw=64` row tiles for prefill I8 MoE units (`0` disables). Prefer YAML `plugin-options: moe-i8-wide-mult:`. |
| `KTQI_MOE_BM128_MULT` | `64` (when `i8_wide=1`) | `0..1024` | Tuning | Enable `rw=128` (`BM=128`) prefill I8 `down` tiles when `K >= 768` and `T >= mult * n_expert` (`0` disables). |
| `KTQI_MOE_UP_RW` | `64` | `64`, `96`, `128` | Tuning | Override MoE prefill `up` / `up_ragged` row tile height in `plugins/ktqi/moe.c`. |
| `KTQI_MOE_SHARED_SUH` | `1` | `0`, `1` | Tuning | Auto-detect layer-shared `suh == suh1` across routed experts on I8 prefill (`0` disables). |
| `RADIANCE_KTQ_EBLOCK_PLACEMENT` | `disk` | `disk`, `ram` | Supported | Placement of `ktq_eblock` tables (`ram` requires unlimited `memlock`). Prefer YAML `plugin-options: engram-placement:`. |
| `KTQI_MOE_H_A8` | `1` | `0`, `1` | Tuning | Fuse `a8g128` quantization into I8 prefill `gate_up`/`up`/`up_ragged` epilogues (`0` opts out to `f16`). Prefer YAML `plugin-options: moe-h-a8:`. |
| `KTQI_MOE_KSN` | unset (auto) | `0`, `1`, `2`, `4`, `8` | Tuning | Force MoE decode K-split slice count (`0` or `1` disables K-split). Prefer YAML `plugin-options: moe-ksn:`. |
| `KTQI_DEC_MIN_BLOCKS` | `6` | `2..16` | Tuning | Minimum 128-feature K blocks per slice for wide decode (`N / 128 >= 16`) in `plugins/ktqi/nt.c`. |
| `KTQI_NARROW_MIN_BLOCKS` | `2` | `1..16` | Tuning | Minimum 128-feature K blocks per slice for narrow decode (`cbs <= 2`) in `plugins/ktqi/nt.c`. |
| `KTQI_KS_OVERRIDE` | `0` (auto) | `1..32` | Tuning | Force global dense K-split slice count (`1` disables K-split) in `plugins/ktqi/nt.c`. |
| `KTQI_T2_CHUNK_MB` | `192` | `16..192` | Tuning | Cap T2 decoded weight chunk size in MiB in `plugins/ktqi/nt.c`. |
| `KTQI_T2_GROUP` | `0` (auto) | `0..128` | Tuning | Set T2 M-block swizzle group size in `plugins/ktqi/nt.c`. |
| `KTQI_T2_BM` | `auto` | `auto`, `64`, `128` | Tuning | Override T2 M-tile height (`auto` picks `128` at `T >= 512`) in `plugins/ktqi/nt.c`. |
| `KTQI_F16_BM128` | `1` | `0`, `1` | Tuning | Enable `BM=128` F16 `nt_pass` for `T = 65..128` (`ksn <= 1` or `K <= 3072`) in `plugins/ktqi/nt.c`. |
| `KTQI_ALDS_MIN_ROWS` | `9` | `2..17` | Tuning | Minimum rows for coalesced ALDS staging on `MT=1` PREP (`17` disables) in `plugins/ktqi/nt.c`. |
| `KTQI_PREP_CHAIN_BLOCKS` | `0` (unbounded) | `0..1024` | Tuning | Cap chained `ktqi_nt_prep` grid blocks (`0` disables cap; `32` if `RADIANCE_CHAIN_UNBOUNDED=0`, `plugins/ktqi/ktqi_nt.hip.h`). |
| `KTQI_RERANK_LEGACY` | `0` | `0`, `1` | Tuning | Force the legacy `ktqi_rerank` path in `plugins/ktqi/rerank.c`. |
| `KTQI_WCACHE` | `0` | `0`, `1` | Debug / Test | Toggle experimental single-plugin scratch weight-plane cache in `plugins/ktqi/nt.c` (disabled by default because Radiance shares transient `RadArgs::scratch` across plugins). |

## Shared Architecture Helpers (`common/ktq_arch/`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQ_FUSE_MULTI_GEMM` | `1` | `0`, `1` | Tuning | Enable fused multi-GEMM horizontal projection dispatch (`ktq_fuse.h`, `rad_block_dflash2_ktq.h`). |
| `RADIANCE_KTQ_PREFILL` | `off` (`f16`) | `off`, `0`, `f16`, `i8t`, `i8g128`, `i8g128:ffn`, `i8g256`, `i8g512`, `i8g1024`, `fp8t`, `fp8g128`, `fp8g256`, `fp8g512`, `fp8g1024` (optional `:ffn` suffix) | Supported | Opt-in runtime override to upgrade `f16`-tagged non-head KTQ body weights (`mad` zero-requant INT8; `cub` fused per-row per-128-K dynamically scaled INT8, no `clip=3.50` truncation) at `M >= 129` without repacking (`M <= 128` stays exact `f16` on `cub`; optional `:ffn` upgrades only FFN weights while keeping attention in exact `f16`; unset/`off`/`f16` keeps exact `f16` T2 prefill so published KLD matches out of the box; baked `mad` `a8g128` weights are unaffected, `ktq_dense_op.h`). |
| `RADIANCE_KTQ_FP8_PREFILL` | unset | `fp8t`, `fp8g128`, `fp8g256`, `fp8g512`, `fp8g1024`, `i8t`, `i8g128`, `off` | Supported | Compatibility alias for `RADIANCE_KTQ_PREFILL` when `RADIANCE_KTQ_PREFILL` is unset (`ktq_dense_op.h`). |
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

## Gemma 4 Architecture Plugin (`gemma4_ktq.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_G4_AR_SANDWICH_ROT` | `1` | `0`, `1` | Tuning | Enable TP2/TP4 fused `g4_ar_sandwich_rmsnorm_rot` to `aq_f16` / `nt_prep` (`gemma4_ktq.cpp`). |
| `RADIANCE_G4_WHT6_OVERLAP` | `0` | `0`, `1` | Tuning | Opt into 2-lane TP prefill overlap under `--tp-wire wht6` (`gemma4_ktq.cpp`). |
| `RADIANCE_G4_WHT6_EXACT_KB` | `160` | integer (`KiB`) | Tuning | Override TP2 exact fused-junction crossover floor under `--tp-wire wht6` (`gemma4_ktq.cpp`). |

## Hy4-Flash Architecture Plugin (`hyv4flash_ktq.so`)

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
| `RADIANCE_HY4_PIPE_ATTN` | `0` | `0`, `1` | Tuning | Run the attention core in two pipeline pieces on lane 1 when `RADIANCE_HY4_PIPE=1` (`hyv4flash.cpp`). |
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
| `RADIANCE_DS41_CHAIN` | `0` | `0`, `1` | Tuning | Enable chaining on shared DeepSeek-V4.1 rows in stock `libr4d` (`deepseek41_ktq` sets `RAD_CHAIN_ALWAYS`). |
| `RADIANCE_DS41_GQ`, `RADIANCE_DS41_K1`, `RADIANCE_DS41_SH_FIRST` | auto | `0`, `1` | Tuning | Override grouped-query, K1, and shared-first scheduling in `deepseek41_ktq.cpp`. |
| `RADIANCE_DS41_ENGRAM_SPLIT`, `RADIANCE_DS41_IDX_SPLIT` | auto | `0`, `1` | Tuning | Split Engram lookups and indexer execution across TP ranks (`deepseek41_ktq.cpp`). |
| `RADIANCE_DS41_OVERLAP`, `RADIANCE_DS41_E2`, `RADIANCE_DS41_NOFILL` | auto | `0`, `1` | Tuning | Control side-stream overlap, E2 dispatch, and no-fill paths in `deepseek41_ktq.cpp`. |
| `RADIANCE_DS41_ROUTER1`, `RADIANCE_DS41_RTAB` | auto | `0`, `1`, int | Tuning | Override single-rank router execution and route-table lookup in `deepseek41_ktq.cpp`. |
| `RADIANCE_DS41_AR8`, `RADIANCE_DS41_AR8_TAIL`, `RADIANCE_DS41_ATTN_PCN`, `RADIANCE_DS41_ARGATHER` | auto | `0`, `1`, int | Tuning | Toggle optional 8-rank collective fusions for companion kernel plugins. |
| `RADIANCE_DS41_DSPARK_WALK_FORM` | `1` (rank `<= 256`), `0` (rank `> 256`) | `0`, `1` | Tuning | Select DSpark Markov walk kernel layout (`0` direct loads, `1` coalesced LDS staging). |

## NemoChonk Architecture and Delta Kernels (`nemochonk_ktq.so`, `libr4d_nemochonk.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_NEMO_MOE_PASS_ROWS` | `4096` | integer | Tuning | Cap routed MoE prefill pass rows per chunk in `nemochonk_ktq.cpp`. |
| `RADIANCE_NEMO_PREFILL_OVERLAP` | `1` | `0`, `1` | Supported | Overlap lane-1 wide-residual and latent ARs with shared FFN on TP2/TP4/TP8 (`0` disables). |
| `RADIANCE_NEMO_TBO` | `0` | `0`, `1` | Tuning | Opt into `2x2048` asymmetric ping-pong TBO for TP4/TP8 prefill (`nemochonk_ktq.cpp`). |
| `RADIANCE_NEMO_MXFP4_DECODE`, `RADIANCE_NEMO_MXFP4_PF_FUSED_UP`, `RADIANCE_NEMO_MXFP4_ZSKIP`, `RADIANCE_NEMO_MXFP4_WGS` | auto | `0`, `1`, int | Tuning | Control MXFP4 decode fast path, fused prefill `up`, ReLU^2 zero-skip, and workgroup count (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_MX_MAX_ACT`, `RADIANCE_NEMO_MX_MAX_SLOTS` | auto, `1024` | integer | Tuning | Set MXFP4 active-row WMMA cutoff and routed slot cap (`1024` default for `c=8`, `rad_block_moe_q_ktq.h`). |
| `RADIANCE_NEMO_GDP_FUSED22`, `RADIANCE_NEMO_GDP_FUSED22_MIN_SEQS`, `RADIANCE_NEMO_GDP_FUSED22_VSPLIT` | auto | `0`, `1`, int | Tuning | Toggle fused 22-operand GDP update, sequence threshold, and Flash-422B `VS=4` V-split (`rad_block_gdp.h`). |
| `RADIANCE_NEMO_GDP_VS`, `RADIANCE_NEMO_GDP_CHUNK_GVS`, `RADIANCE_NEMO_GDP_FUSE_REPLAY` | auto | `1`/`4`/`8`, `8`/`16`/`auto`, `0`/`1` | Tuning | Override explicit GDP V-split, `nemo_gdp_chunk` `GVS`, and replay fusion (`rad_block_gdp.h`). |
| `RADIANCE_NEMO_ROUTER_W128` | auto | `0`, `1` | Tuning | Toggle `w128` sigmoid router kernel (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_AR_SLOT_MIB` | `10` | `1..64` | Tuning | Set N-rank P2P scratch slot cap in MiB (`10` = 1-chunk 4K WHT6 on TP4, `libr4d_nemochonk`). |
| `RADIANCE_NEMO_WHT6_MAX_BLKS`, `RADIANCE_NEMO_WHT6_OVERLAP_BLOCKS` | `64`, `32` | `1..64`, `4..16`/`1..32` | Tuning | Set non-overlapped WHT6 block cap and overlap=1 WHT6 block cap (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_SDSA_DENSE_BYPASS`, `RADIANCE_NEMO_SDSA_FUSED`, `RADIANCE_NEMO_FUSE_SDSA_PREP`, `RADIANCE_NEMO_SDSA_FUSED_OQ` | auto | `0`, `1` | Tuning | Toggle SDSA dense bypass, sparse fusions, prep fusion, and fused `o_q` quantizer (`rad_block_sdsa.h`). |
| `RADIANCE_NEMO_SDSA_STOCK_PF`, `RADIANCE_NEMO_SDSA_L3_MB`, `RADIANCE_NEMO_SDSA_ROW_SHARD` | auto | `0`, `1`, int | Tuning | Opt into stock prefill MQA, 64 MiB MALL score slicing, and TP SDSA row sharding (`rad_block_sdsa.h`). |
| `RADIANCE_NEMO_SHARD_DSA` | `1` | `0`, `1` | Tuning | Shard SDSA indexer scoring and top-k selection to local TP query rows (`0` disables, `rad_block_sdsa.h`). |
| `RADIANCE_NEMO_SHARD_SHARED`, `RADIANCE_NEMO_SIDE_SHARED`, `RADIANCE_NEMO_SHARD_FC2` | auto | `0`, `1` | Tuning | Toggle shared-expert sharding, shared-expert overlap, and `fc2` sharding (`rad_block_latent_moe_ktq.h`). |
| `RADIANCE_NEMO_WIDTH_SPLIT`, `RADIANCE_NEMO_MTP_WIDTH_SPLIT` | auto | `0`, `1` | Tuning | Width-shard trunk and MTP routed experts across TP ranks (`rad_block_latent_moe_ktq.h`). |
| `RADIANCE_NEMO_FUSE_LAT_GATHER_AR`, `RADIANCE_NEMO_FUSE_AR_READ`, `RADIANCE_NEMO_PACK_AR3840` | auto | `0`, `1` | Tuning | Toggle latent gather AR fusion, wide-residual AR-read fusion, and packed 3840 AR (`rad_block_wide_resid.h`). |
| `RADIANCE_NEMO_FUSE_FC1_QFP8`, `RADIANCE_NEMO_FUSE_UP_RELU2` | auto | `0`, `1` | Tuning | Toggle `all-g128` prefill FP8 and clamped-ReLU^2 fusions (`rad_block_latent_moe_ktq.h`). |
| `RADIANCE_NEMO_MQA_H32_BQ1`, `RADIANCE_NEMO_MQA_H16_BQ2`, `RADIANCE_NEMO_MQA_PAIR_OQ` | `1`, `0`, `1` | `0`, `1` | Tuning | Toggle `H=32` `BQ=1` sparse MQA prefill, opt-in `H=16` `BQ=2`, and fused `o_q` claim (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_I8KPAR2`, `RADIANCE_NEMO_I8KPAR2_EXT`, `RADIANCE_NEMO_I8KPAR2_IQ8R` | auto | `0`, `1` | Tuning | Toggle `kpar2` (`M <= 32`), `kpar2_ext` (`M <= 16`), and opt-in IQ8R `g=256` claims (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_I8KPAR2_CHAIN`, `RADIANCE_NEMO_I8KPAR2_PRELOAD`, `RADIANCE_NEMO_KPAR2_BLOCKS`, `RADIANCE_NEMO_KPAR2_KW` | auto | `0`, `1`, int | Tuning | Control `kpar2` chaining, weight preload, grid blocks (`64`/`128`), and K-wave split (`libr4d_nemochonk`). |
| `RADIANCE_NEMO_MTP_FUSE`, `RADIANCE_NEMO_MTP_AR_FUSE`, `RADIANCE_NEMO_MTP_SHARD_EH`, `RADIANCE_MTP_RERANK` | auto | `0`, `1` | Tuning | Toggle coupled 2-bit MTP fusions, sharded `eh_proj` (`0` default), and MTP logit rerank (`rad_block_ml5_mtp.h`). |

## Muse Glimmer Architecture and Delta Kernels (`museglimmer_ktq.so`, `libr4d_museglimmer.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `RADIANCE_MUSE_FUSE_QK_KV` | `1` | `0`, `1` | Tuning | Enable fused wave-packed `muse_qk_norm_rope_kv` via `libr4d_museglimmer.so` (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_ROPE_TABLE` | `1` | `0`, `1` | Tuning | Precompute NeoX RoPE sin/cos lookup table (`muse_rope_table`) once per step (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_ATTN_GATE` | `1` | `0`, `1` | Tuning | Fuse attention sigmoid gate into chained `libr4d_museglimmer` `GQA=16`/`GQA=8` attention (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_ATTN_GATE_ROT` | `1` | `0`, `1` | Tuning | Fuse output Hadamard rotation into `muse_attn_paged_gate_rot` (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_ELEM` | `1` | `0`, `1` | Tuning | Enable fused `muse_sigmoid_mul`, `muse_post_norm_add`, and `muse_sandwich_norm` kernels (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_AR_SW` | `1` | `0`, `1` | Tuning | Enable fused TP2/TP4 `muse_ar_post_norm_add` and `muse_ar_sandwich_norm` collectives (`M <= 128`, P2P + `_host`). |
| `RADIANCE_MUSE_AR_SANDWICH_ROT` | `1` | `0`, `1` | Tuning | Fuse `muse_sandwich_norm_rot` and TP2/TP4 `muse_ar_sandwich_norm_rot` rotation into `aq_f16` (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_FUSE_LOGITS_CAP` | `1` | `0`, `1` | Tuning | Enable chained persistent-WMMA logits plus tanh softcap kernel (`muse_logits_gemm_softcap`). |
| `RADIANCE_MUSE_FVA3` | `1` | `0`, `1` | Tuning | Enable KV-only first-verify fast path (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_PREFILL_PIPE` | `1` on exact wire, `0` on lossy wire | `0`, `1` | Tuning | Enable 2-lane TP prefill overlap (`museglimmer_ktq.cpp`). |
| `RADIANCE_MUSE_DFLASH_PREFETCH` | `12 MiB` | bytes | Tuning | Set DFlash-2 weight prefetch budget on `museglimmer_ktq`. |
| `RADIANCE_MUSE_DRAFT_TREE` | `0` | `0`, `1` | Supported | Opt-in lossless 16-node DFlash-2 tree verification (`RadArchProbe::tree_pays = 1`, `museglimmer_ktq.cpp`). |
| `R4D_MUSE_ATTN_WMMA`, `R4D_MUSE_ATTN_BUDGET` | `1`, auto | `0`/`1`, int | Tuning | Toggle RDNA 4 `v_wmma_f32_16x16x16` GQA=16 attention and split-KV workgroup budget in `libr4d_museglimmer.so`. |

## RDNA 4 Delta Kernel Plugins (`libr4d_bailing`, `libr4d_deepseek41`, `libr4d_gemma4`, `libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_nemochonk`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_ricursive`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `R4D_AR_MAX_BLOCKS` | auto | integer | Tuning | Cap workgroup blocks used by `libr4d_hy4flash` (`r4d_ar_entry.hip`) and `libr4d_deepseek41` (`r4d_ar8_mhc.hip`) all-reduce kernels. |
| `RADIANCE_CHAIN_UNBOUNDED` | `1` | `0`, `1` | Tuning | Lift legacy 384-wave AQL `chain_room()` grid caps across `ktqi` and `libr4d_*` delta kernel plugins (`0` restores 384-wave cap). |
| `RADIANCE_R4D_CHAIN_SKIP` | unset | non-empty | Debug / Test | Disable kernel chaining export in `libr4d_qwen4_prefill`, `libr4d_qwen4moe`, and `libr4d_deepseek41` for A/B debugging (`r4d_rows.cpp`). |
| `RAD_R4D_TRACE` | `0` | `0`, `1` | Debug / Test | Trace delta kernel dispatches across `libr4d_*` delta kernel plugins (`r4d_args.h`). |

## KTQ Quantizer Importer Plugin (`ktqquant.so`)

| Variable | Default | Values | Stability | Description |
|---|---|---|---|---|
| `KTQ_HEPH_THREADS` | unset (uses `OMP_NUM_THREADS` or CPU affinity mask up to `32`) | `1..64` | Tuning | Override worker thread count for `heph_quantize()` row-band packing and verification during `rad-convert` (`plugins/ktquant/heph_quant.cpp`). |

## See Also

- [docs/BUILD.md](BUILD.md): Build options, CMake toggles, and GPU gate usage.
- [docs/GLOSSARY.md](GLOSSARY.md): Definitions of KTQ and Radiance terms.
