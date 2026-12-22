# libr4d_gemma4

RDNA 4 (`gfx1201`) out-of-tree chained delta kernel plugin for Gemma 4 Dense (`31B`, `12B`, `E4B`, `E2B`) on Radiance ABI 52 (`v2.12.0`).

## Exported Kernels

Every kernel exports `rad_kernel_chain() == 2` and matches Radiance `v2.12.0` `abi/rad_op_schemas.h` verbatim (`0` `rad-schemas` disagreements):

- `ar_sandwich_rmsnorm` (`world_size=2` and `world_size=4`, P2P + `_host`, priority `600`): pure-BF16 chained exact all-reduce + optional post-RMSNorm + residual add + layer scalar + pre-RMSNorm into `y`, writing zero dead `q8`/`s8` bytes.
- `ar_rmsnorm_quant_i8` (`world_size=4`, `M=1..4`, P2P + `_host`, priority `60`): chained one-shot 4-rank exact all-reduce + sandwich RMSNorm + per-row w4a8 int8 quantiser.
- `rmsnorm_quant_i8` (priority `600`): chained Wave32 sandwich RMSNorm + per-row w4a8 fragment-order int8 quantiser bit-identical to `libgeneric`.
- `logits_gemm` (`i8g128` `r4d.i8lm.r128`, priority `65`): chained `M=1..2` MVM and `M=3..64` WMMA int8 `lm_head` with `RADIANCE_CHAIN_UNBOUNDED` support and RDNA 4 2048-wave cliff guard on both chained and unchained grids.
- `cast` (`bf16 -> bf16`, `M <= 64`, `n <= 16384`, priority `600`): chained coalesced vectorized 2D/inner-strided copy replacing `hipMemcpy2DAsync` SDMA drains in MTP heads and DFlash taps.
- `q_norm_rope` (`head_dim in {128, 256, 512}`, priority `600`): chained 1-D grid per-head Q RMSNorm + NeoX and proportional RoPE.
- `attn_paged` and `attn_paged_qrow`:
  - `h256`, `gqa=4` (`q_len 1..16`) and `gqa=8` (`q_len 1..8`), `window >= 1`, `bf16`/`i8` KV (priority `75`): 0-spill `NS=2` `DQ=128` WMMA split-KV decode/verify for Gemma 4 E4B and E2B sliding layers.
  - `h512`, `gqa=16` (`attn_paged_qrow` and `attn_paged`) and `gqa=4/8` (`attn_paged`), `q_len 1..64`, `bf16`/`i8` KV (priority `55`): chained scalar split-KV decode/verify for Gemma 4 12B TP1 and E4B/E2B global layers.

## Graceful Absence

`gemma4_ktq` does not require `libr4d_gemma4`. When `libr4d_gemma4.so` is absent, `gemma4_ktq` falls back cleanly to stock `libr4d` and `libgeneric` kernels.
