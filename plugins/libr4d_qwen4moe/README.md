# libr4d_qwen4moe

Minimal RDNA4 (`gfx1201`) delta kernel plugin for Radiance ABI 46.

## Purpose

Stock Radiance v2.4.1 registers `head_dim = 256, block_size = 4` paged attention only for `gqa = 12` and `gqa = 6` (Qwen3.8-Flash-Next's 24Q/2KV geometry), `qsa_score` up to 8 indexer heads, and `head_dim = 128, block_size = 16` sliding-window attention only for `gqa = 1, 2, 4, 16`. Qwen4-MoE (`huggingface/transformers#51678`) and Qwen4-35B-A3B (`sgl-amd-mono#227`) plus `RadixArk/Qwen4-35B-A3B-Dflash2` require:

- QSA paged attention (16 rows): `head_dim = 256, block_size = 4` at `gqa = 8` (TP1/TP2, decode verify width `<= 8`) and `gqa = 4` (TP4 with replicated KV, decode verify width `<= 16`), across `bf16`, `i8`, `i4r`, and `i6r` KV caches.
- DFlash2 sliding-window paged attention (4 rows): `head_dim = 128, gqa = 8, block_size = 16, window >= 1` (TP1/TP2, decode verify width `<= 8`, causal and non-causal block diffusion), across `bf16` and `i8` KV caches.
- QSA indexer score (1 row): `qsa_score_bf16_h16` for 9..16 indexer query heads (Qwen4 dense `indexer_n_heads = 16`).

This delta plugin registers all 21 kernel rows with level-2 kernel chaining on all decode rows and `qsa_score_bf16_h16`. All other Qwen4-Exp / Qwen4-MoE ops (`hc_read`, `hc_write`, `mhc_contract`, `qsa_block_key`, `ple_*`, `gdn_*`, `mtp_enter`, `dflash_conv`, `dflash_select`) are already served by stock `libr4d.so`.
