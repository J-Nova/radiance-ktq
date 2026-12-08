# libr4d_bailing

RDNA 4 (`gfx1201`) out-of-tree BF16 WMMA kernel plugin for decompressed MLA prefill expansion on stock Radiance `v2.6.0` (plugin ABI 48).

## Role

Stock Radiance `v2.6.0` `libr4d.so` runs `mla_expand_paged` and `mla_expand_rows` with scalar FMA loops (`expand_kv`) plus a separate `expand_fill` / `expand_rows_fill` pass.
`libr4d_bailing.so` replaces both ops at priority `250` with an LDS-staged `gfx1201` BF16 WMMA kernel that computes `K_nope[128]` and `V[128]` and fuses the `RoPE[64]` copy and zero-pad stores (`[192..255]` and `[384..511]`) into one launch.
It matches the stock `mla_expand_paged` and `mla_expand_rows` schemas with zero disagreements (`rad-schemas`: 0 disagree), zero register spills, zero private scratch, and zero waterfall loops.

## Implemented Ops

- `mla_expand_paged` (`mla_expand_paged_wmma_bf16`, priority `250`): expands a paged latent cache block `[offset, offset + rows)` through `kv_b` into the `[pages, heads, block_size, 512]` scratch page, zeros dead rows (`srow >= seqused` or missing pages), writes the per-sequence block extent `eo`, and fuses RoPE copy and pad zeroing.
- `mla_expand_rows` (`mla_expand_rows_wmma_bf16`, priority `250`): expands active batch rows from `[M, >= 576]` through `kv_b` into each sequence's scratch slot via `cu_seqlens`, fuses RoPE copy and pad zeroing, and fills the optional scratch identity `pages` table.

Both ops are prefill-only (`rad_kernel_chain == 0`) and stateless (`rad_kernel_concurrent == 1`).

## Usage

Load `libr4d_bailing` ahead of stock `libr4d`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_bailing,libr4d,libavx,ktqi,spechub"
```

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
