# libr4d_gemma4

RDNA 4 (`gfx1201`) out-of-tree chained delta kernel plugin for Gemma 4 Dense (`31B`, `12B`, `E4B`, `E2B`) and `26B-A4B` MoE on Radiance `v2.13.0` (Plugin ABI 53).

## Exported Kernels

Every kernel exports `rad_kernel_chain() == 2`. Eight stock op schemas match Radiance `v2.13.0` `abi/rad_op_schemas.h` verbatim, alongside custom schemas `g4_ar_sandwich_rmsnorm_rot` and `g4_sandwich_rmsnorm`.

- `ar_sandwich_rmsnorm` (`world_size=2` and `world_size=4`, P2P + `_host`, priority `600`): Pure-BF16 chained exact all-reduce + optional post-RMSNorm + residual add + layer scalar + pre-RMSNorm into `y`, writing zero dead `q8`/`s8` bytes.
- `g4_ar_sandwich_rmsnorm_rot` (`world_size=2` and `world_size=4`, P2P + `_host`, priority `600`): Chained exact all-reduce + sandwich RMSNorm + 1..4 plane `suh` scaling + FWHT128 FP16 rotation in one launch.
- `ar_rmsnorm_quant_i8` (`world_size=4`, `M=1..4`, P2P + `_host`, priority `60`): Chained one-shot 4-rank exact all-reduce + sandwich RMSNorm + per-row w4a8 int8 quantizer.
- `g4_sandwich_rmsnorm` (priority `600`): Single-card chained pure-BF16 sandwich RMSNorm writing zero dead `q8`/`s8` bytes. Used in prefill overlap, `wht6` verify, and `gemma4_ktq` junctions (Dense and `26B-A4B` MoE).
- `rmsnorm_quant_i8` (priority `600`): Chained Wave32 sandwich RMSNorm + per-row w4a8 fragment-order int8 quantizer bit-identical to `libgeneric`.
- `logits_gemm` (`i8g128` `r4d.i8lm.r128`, priority `65`): Chained `M=1..2` MVM, chained `M=3..64` WMMA, and unchained `M > 64` `MH=2` WMMA int8 `lm_head`. Supports `RADIANCE_CHAIN_UNBOUNDED` and applies the RDNA 4 2048-wave cliff guard on chained and unchained grids.
- `cast` (`bf16 -> bf16`, `M <= 64`, `n <= 16384`, priority `600`): Chained vectorized 2D/inner-strided copy replacing `hipMemcpy2DAsync` SDMA drains in MTP heads and DFlash taps.
- `q_norm_rope` (`head_dim in {128, 256, 512}`, priority `600`): Chained 1-D per-head Q RMSNorm + NeoX and proportional RoPE.
- `attn_paged` and `attn_paged_qrow`:
  - `h256`, `gqa=4` (`q_len 1..16`) and `gqa=8` (`q_len 1..8`), `window >= 1`, `bf16`/`i8` KV (priority `75`): Chained 0-spill `NS=2` `DQ=128` WMMA split-KV decode/verify for Gemma 4 E4B and E2B sliding layers.
  - `h512`, `gqa=4/8/16`, `q_len 1..64`, `bf16`/`i8` KV (priority `55`): Chained 0-spill `NS=4` `DQ=128` WMMA split-KV decode/verify for Gemma 4 31B, 12B, E4B, and E2B global layers.

## Graceful Absence

`gemma4_ktq` does not require `libr4d_gemma4`. When `libr4d_gemma4.so` is absent, `gemma4_ktq` falls back cleanly to stock `libr4d` and `libgeneric` kernels.

## See Also

- [Build Guide](../../docs/BUILD.md) | [gemma4_ktq](../gemma4_ktq/README.md)
