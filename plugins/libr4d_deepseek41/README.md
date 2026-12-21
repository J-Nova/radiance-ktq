# `libr4d_deepseek41`

Out-of-tree RDNA 4 (`gfx1201`) kernel library (`libr4d_deepseek41.so`) for DeepSeek-V4.1-Flash KTQ-v1 serving on Radiance v2.11.0 (ABI 52).

Place `libr4d_deepseek41` ahead of stock `libr4d` in `server.kernels:` (see [`examples/deepseek-v4.1-flash-tp8.yaml`](../../examples/deepseek-v4.1-flash-tp8.yaml)). All decode/verify and collective rows declare `rad_kernel_chain(i) == 2` and run both plain (`chain=0`) and chained (`r4dchain`, `chain=1`) forms with `s_dcache_inv` acquire; prefill-only rows stay plain (`rad_kernel_chain(i) == 0`).

## Implemented Operations (13 Schemas, 25 Kernel Rows)

| Category | Ops | Summary |
| :--- | :--- | :--- |
| 8-rank chained collectives | `all_reduce`, `all_gather` | 1-shot and ring-pipelined 2-shot P2P + host-mailbox twins, ascending-rank FP32 fold, 4 MiB windowed slots (`<= 64 MiB/card` standing scratch). |
| 8-rank mHC junctions | `ar_mhc_post_collapse_rmsnorm`, `ar_gather_mhc_post_collapse_rmsnorm` | Fuses exact 8-rank AR (plus optional MoE gather + shared fold) directly into mHC post + collapse + RMSNorm (`M <= 64`, 1-shot wide and 2-shot tail). |
| Routing and attention fusions | `router_scored_topk_scatter`, `gemm_nt_ggml_pair`, `rmsnorm_rope_roundtrip_kv_store` | Single-WG `sqrtsoftplus`/`sigmoid`/`softmax` top-k + stable scatter, Q8_0 paired `q_a`+`kv_g` BF16-WMMA, and fused window key norm + RoPE + roundtrip + paged BF16 store. |
| Sparse indexer fast paths | `index_score`, `index_topk` | Streamed 8-key FP8 `index_score` (`M <= 48`, `H=32`, `D=128`) and register-held top-512 radix select (`index_topk`) with clean `C <= 2048` and split-chunk paths. |
| DSpark fast paths | `dspark_walk_step`, `moe_gemm_q`, `swiglu_clamped_quant_fp8` | Chained full-vocab Markov walk (`form=0` and LDS `form=1`), chained persistent ballot-compacted MXFP4 MoE decode (`M <= 48`), and chained clamped SwiGLU + per-128 FP8 quantizer. |
| Prefill fast path | `rope_rows_roundtrip` | Vectorized `uint4` GPT-J RoPE + block-32 roundtrip (`M >= 64`; `gemm_nt_f32` stays on stock Radiance v2.11.0 BF16 WMMA). |

## Safety and Verification

- Refuses non-gfx12 GPUs cleanly in `rad_plugin_open()` via KFD topology check (`RAD_E_UNSUPPORTED`).
- All 9 overridden stock op schemas match Radiance ABI 52 (`rad-schemas`: 0 disagree).
- Enables unbounded GPU kernel chaining by default on Radiance v2.12.0 (`RADIANCE_CHAIN_UNBOUNDED=1`); set `RADIANCE_CHAIN_UNBOUNDED=0` to restore the legacy 384-wave `chain_room()` cap.
- Verified with `libr4d_deepseek41_claim_test` (host ABI/schema/KFD test), `libr4d_deepseek41_gpu_test` (RDNA 4 single-GPU + 8-rank multi-thread host-mailbox test), `tools/spill_audit_oot.py --check --check-scratch --check-waterfall`, and `tools/chain_scalar_audit_oot.py --check`.
