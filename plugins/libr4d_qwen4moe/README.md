# libr4d_qwen4moe

Minimal RDNA4 (`gfx1201`) delta kernel plugin for Radiance ABI 46.

## Purpose

Stock Radiance v2.4.1 registers `head_dim = 256, block_size = 4` paged attention only for `gqa = 12` and `gqa = 6` (Qwen3.8-Flash-Next's 24Q/2KV geometry). Qwen4-MoE (`huggingface/transformers#51678`) and Qwen4-35B-A3B (`sgl-amd-mono#227`) use `16` query heads over `2` KV heads at `head_dim = 256` with QSA `block_size = 4`:

- TP1 and TP2: `gqa = 8`, `head_dim = 256`, `block_size = 4` (decode verify width `<= 8`).
- TP4 (KV replicated across rank pairs): `gqa = 4`, `head_dim = 256`, `block_size = 4` (decode verify width `<= 16`).

This delta plugin registers those 16 `attn_paged` rows (prefill and decode across `bf16`, `i8`, `i4r`, and `i6r` KV caches) with level-2 kernel chaining on all decode rows. All other Qwen4-Exp / Qwen4-MoE ops (`hc_read`, `hc_write`, `qsa_score`, `qsa_block_key`, `ple_*`, `gdn_*`, `mtp_enter`) are already served by stock `libr4d.so`.
