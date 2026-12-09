# libr4d_qwen4moe

RDNA 4 (`gfx1201`) pure delta kernel plugin for Qwen4-35B-A3B and Qwen4 dense models on Radiance v2.8.0 (ABI 49).

## Exported Kernels

Stock Radiance `v2.8.0` `libr4d.so` natively provides Qwen4-35B-A3B QSA paged attention (`head_dim = 256`, `block_size = 4`, `gqa = 8/4` across `bf16`, `i8`, `i4r`, and `i6r` KV caches), `qsa_work_bkey_tail`, DFlash2 sliding-window attention and fused convolutions (`dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`), and chained BF16 HyperConn (`hc_write`, `hc_read`, `hc_write_read`).

`libr4d_qwen4moe.so` exports only the ops absent from stock `v2.8.0`, with zero stock kernel overrides and level-2 ABI kernel chaining (`rad_kernel_chain == 2`):

- `qsa_score_bf16_h16` (`qsa_score`): 9..16 query-head QSA indexer block score for Qwen4 dense (`indexer_n_heads = 16`; stock caps at 8 heads).
- `gather_hc_write_bf16` (`gather_hc_write`): TP1 fused MoE gather (+ optional sigmoid shared arm) and BF16 HyperConn write.
- `gather_hc_write_read_bf16` (`gather_hc_write_read`): TP1 fused MoE gather -> BF16 HyperConn write-read junction.
- `ar_hc_write_read_bf16` / `ar_hc_write_read_bf16_host` (`ar_hc_write_read`): TP2 exact-wire P2P and host-mailbox all-reduce -> BF16 HyperConn write-read junction.
- `ar_gather_hc_write_read_bf16` / `ar_gather_hc_write_read_bf16_host` (`ar_gather_hc_write_read`): TP2 exact-wire P2P and host-mailbox MoE gather -> all-reduce -> BF16 HyperConn write-read junction.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
