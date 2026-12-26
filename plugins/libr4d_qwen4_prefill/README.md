# libr4d_qwen4_prefill

Output plugin: `kernels/libr4d_qwen4_prefill.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

This RDNA 4 (`gfx1201`) kernel plugin accelerates sparse QSA prefill for Qwen4-35B-A3B.
Stock `libr4d.so` provides only single-row decode (`attn_decode_ghq_h256_gqa{4,8}_bs4_i8`) for `attn_paged_gate_had_quant`.
This plugin adds multi-row (`BQ=2` and `BQ=4`) prefill kernels for `num_seqs >= 32`.

## Implemented Op

The plugin exports 1 op schema and 2 kernel rows at priority `250`.
It matches stock Radiance `v2.13.0` ABI 53 `attn_paged_gate_had_quant` with zero schema disagreements.
It exports `rad_kernel_chain == 2` for chained decode (`num_seqs < 32`).
Prefill (`num_seqs >= 32`) launches unchained kernels so AQL keeps the barrier bit.

| Kernel Row | Op | Target | Role |
|---|---|---|---|
| `attn_qsa_pair_ghq_h256_gqa8_bs4_i8` | `attn_paged_gate_had_quant` | `gqa = 8` (TP1/TP2) | `BQ = 2` paired-row prefill for `num_seqs >= 32` (`head_dim = 256`, `block_size = 4`, `kv_dtype = i8`). |
| `attn_qsa_quad_ghq_h256_gqa4_bs4_i8` | `attn_paged_gate_had_quant` | `gqa = 4` (TP4) | `BQ = 4` quad-row prefill for `num_seqs >= 32` with up to 4x KV HBM reuse. |

Key capabilities:

- Deduplicates shared 4-token KV pages inline across query rows for any physical page order.
- Fuses the sigmoid output gate, 128-wide FWHT, and symmetric int8 quantization into one launch.
- Guards masked partial tail pages against uninitialized scale values.
- Falls back to split-KV decode and combine for `num_seqs < 32` to saturate all 64 CUs.

See `r4d_attn_qsa_pair_i8.hip` for register, WMMA fill, and wave-merge details.

## Usage

Load `libr4d_qwen4_prefill` ahead of `libr4d_qwen4moe`, stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-qwen4-prefill -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_QWEN4_PREFILL_KERNELS=ON
cmake --build build-qwen4-prefill --target libr4d_qwen4_prefill libr4d_qwen4_prefill_host_test libr4d_qwen4_prefill_claim_test libr4d_qwen4_prefill_gpu_test -j
ctest --test-dir build-qwen4-prefill -R libr4d_qwen4_prefill -L host --output-on-failure
ctest --test-dir build-qwen4-prefill -R libr4d_qwen4_prefill_gpu_test --output-on-failure
```

## See Also

- [Qwen 4 Architecture Plugin (`plugins/qwen4_ktq/README.md`)](../qwen4_ktq/README.md)
- [Qwen 4 Delta Kernel Plugin (`plugins/libr4d_qwen4moe/README.md`)](../libr4d_qwen4moe/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
