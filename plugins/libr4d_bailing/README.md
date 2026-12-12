# libr4d_bailing

Output plugin: `kernels/libr4d_bailing.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

RDNA 4 (`gfx1201`) out-of-tree BF16 WMMA kernel plugin for decompressed MLA prefill expansion on Ling / Bailing hybrid MoE models.

## Role

`libr4d_bailing.so` provides RDNA 4 (`gfx1201`) BF16 WMMA `mla_expand_paged` and `mla_expand_rows` kernels at priority `250` that compute `K_nope[128]` and `V[128]` and fuse the `RoPE[64]` copy and zero-pad stores (`[192..255]` and `[384..511]`) into one launch. On Radiance `v2.9.0`, stock `libr4d.so` also ships BF16 WMMA `mla_expand_paged` and `mla_expand_rows`, so `libr4d_bailing.so` is optional unless testing OOT Ling delta kernels.

It exports **2 op schemas / 2 kernel rows**, matches the stock schemas with zero disagreements (`rad-schemas`: 0 disagree), and compiles with zero register spills, zero private scratch, and zero waterfall loops.

## Implemented Ops

| Kernel Row | Op | Priority | Role |
|---|---|---|---|
| `mla_expand_paged_wmma_bf16` | `mla_expand_paged` | `250` | Expands a paged latent cache block `[offset, offset + rows)` through `kv_b` into the `[pages, heads, block_size, 512]` scratch page, zeros dead rows (`srow >= seqused` or missing pages), writes the per-sequence block extent `eo`, and fuses RoPE copy and pad zeroing. |
| `mla_expand_rows_wmma_bf16` | `mla_expand_rows` | `250` | Expands active batch rows from `[M, >= 576]` through `kv_b` into each sequence's scratch slot via `cu_seqlens`, fuses RoPE copy and pad zeroing, and fills the optional scratch identity `pages` table. |

Both ops are prefill-only (`rad_kernel_chain == 0`) and stateless (`rad_kernel_concurrent == 1`).

## Usage

Load `libr4d_bailing` ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_bailing,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-bailing-kernels -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_BAILING_KERNELS=ON
cmake --build build-bailing-kernels --target libr4d_bailing libr4d_bailing_host_test libr4d_bailing_claim_test libr4d_bailing_gpu_test -j
ctest --test-dir build-bailing-kernels -R libr4d_bailing -L host --output-on-failure
ctest --test-dir build-bailing-kernels -R libr4d_bailing_gpu_test --output-on-failure
```

## See Also

- [Bailing Architecture Plugin (`plugins/bailing_ktq/README.md`)](../bailing_ktq/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
