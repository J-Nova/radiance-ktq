# libr4d_qwen4moe

RDNA 4 (`gfx1201`) delta kernel plugin for Qwen4-35B-A3B and Qwen4 dense models on Radiance v2.6.0 (ABI 48).

## Exported Kernels

Stock Radiance `v2.6.0` `libr4d.so` natively provides Qwen4-35B-A3B QSA paged attention (`head_dim = 256`, `block_size = 4`, `gqa = 8/4` across `bf16`, `i8`, `i4r`, and `i6r` KV caches) and DFlash2 sliding-window attention (`head_dim = 128`, `gqa = 8`, `block_size = 16`, `window >= 1`).

All exported kernels support level-2 ABI kernel chaining (`rad_kernel_chain == 2`):

- `qsa_score_bf16_h16` (`qsa_score`): 9..16 query-head QSA indexer block score for Qwen4 dense (`indexer_n_heads = 16`).
- `dflash_conv_had_quant_i8g_bf16` (`dflash_conv_had_quant_i8g`): fused DFlash2 prepare convolution (BF16 rounded) + 128-wide FWHT + symmetric int8 activation quantization (group 128 or 256).
- `dflash_conv_add_rmsnorm_bf16` (`dflash_conv_add_rmsnorm`): fused DFlash2 finish convolution (BF16 rounded) + in-place residual add + RMSNorm.
- `qsa_work_bkey_tail_bf16` (`qsa_work_bkey_tail`): fused Qwen4 QSA indexer key side (`qsa_work` + `qsa_block_key` + alias-free bounded `qsa_tail_store`).

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
