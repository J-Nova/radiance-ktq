# libr4d_qwen4moe

Minimal RDNA 4 (`gfx1201`) delta kernel plugin for Radiance ABI 47.

## Purpose

Stock Radiance `v2.5.0` `libr4d.so` natively provides Qwen4-35B-A3B QSA paged attention (`head_dim = 256`, `block_size = 4`, `gqa = 8/4` across `bf16`, `i8`, `i4r`, and `i6r` KV caches) and DFlash2 sliding-window attention (`head_dim = 128`, `gqa = 8`, `block_size = 16`, `window >= 1`).

Stock `libr4d.so` `qsa_score` supports up to 8 indexer query heads. This delta plugin supplies the single missing kernel row for Qwen4 dense models (`indexer_n_heads = 16`):

- `qsa_score_bf16_h16` (`1` kernel, `1` schema, level-2 GPU kernel chaining): QSA indexer block scoring for `9..16` query heads.

Qwen4-35B-A3B runs directly on stock `libr4d,libavx,exl3i,spechub` without loading `libr4d_qwen4moe`. Prepend `libr4d_qwen4moe` ahead of `libr4d` only when serving a Qwen4 dense checkpoint with `indexer_n_heads > 8`.
