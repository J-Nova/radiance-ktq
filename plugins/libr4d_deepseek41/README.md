# `libr4d_deepseek41`

Out-of-tree RDNA 4 (`gfx1201`) kernel library (`libr4d_deepseek41.so`) for DeepSeek-V4.1-Flash KTQ-v1 on Radiance v2.13.0 (ABI 53).

Radiance auto-loads `libr4d_deepseek41.so` from `RADIANCE_HOME` (see [`examples/deepseek-v4.1-flash-tp8.yaml`](../../examples/deepseek-v4.1-flash-tp8.yaml)). All 21 kernel rows declare `rad_kernel_chain(i) == 2` and run plain (`chain=0`) or chained (`r4dchain`, `chain=1`) with `s_dcache_inv` acquire.

## Implemented Operations (10 Schemas, 21 Kernel Rows)

| Category | Ops | Summary |
| :--- | :--- | :--- |
| 8-rank chained collectives | `all_reduce`, `all_gather` | 1-shot and ring-pipelined 2-shot P2P and host-mailbox twins, ascending-rank FP32 fold, 4 MiB windowed slots (`<= 64 MiB/card`). |
| 8-rank mHC junctions | `ar_mhc_post_collapse_rmsnorm`, `ar_gather_mhc_post_collapse_rmsnorm` | Fuses exact 8-rank AR (and optional MoE gather) into mHC post, collapse, and RMSNorm (`M <= 64`). |
| Routing and attention fusions | `router_scored_topk_scatter`, `gemm_nt_ggml_pair`, `rmsnorm_rope_roundtrip_kv_store` | Single-WG top-k scatter (`top_k <= 32`), Q8_0 paired `q_a`+`kv_g` BF16-WMMA, and fused key norm, RoPE, roundtrip, and paged BF16 store. |
| Sparse indexer fast paths | `index_score`, `index_topk` | Streamed 8-key FP8 `index_score` (`M <= 48`, `H=32`, `D=128`) and register-held top-512 radix select (`index_topk`). |
| MXFP4 MoE decode | `moe_gemm_q` | Persistent ballot-compacted direct-dot MXFP4 MoE decode (`M <= 48`); `dspark_walk_step`, `swiglu_clamped_quant_fp8`, `rope_rows_roundtrip`, and `gemm_nt_f32` run on stock Radiance v2.13.0. |

## Safety and Verification

- Refuses non-gfx12 GPUs in `rad_plugin_open()` via KFD topology check (`RAD_E_UNSUPPORTED`).
- Matches all 9 overridden stock op schemas to Radiance ABI 53 (`rad-schemas`: 0 disagree).
- Runs with unbounded GPU kernel chaining on Radiance v2.13.0 (`RADIANCE_CHAIN_UNBOUNDED=1`). Set `RADIANCE_CHAIN_UNBOUNDED=0` to restore the 384-wave `chain_room()` cap.
- Verify host contracts with `libr4d_deepseek41_claim_test` and GPU kernels with `libr4d_deepseek41_gpu_test`.
- Run `python3 tools/spill_audit_oot.py <build-dir-or-.so> --check --check-scratch --check-waterfall` and `python3 tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check` (see [Build Guide](../../docs/BUILD.md) for `<radiance-v2.13.0-sdk>`).
