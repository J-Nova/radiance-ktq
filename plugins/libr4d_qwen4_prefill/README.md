# libr4d_qwen4_prefill

Output plugin: `kernels/libr4d_qwen4_prefill.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

RDNA 4 (`gfx1201`) out-of-tree sparse QSA prefill kernel plugin for Qwen4-35B-A3B. Stock Radiance `v2.11.0` `libr4d.so` provides only single-sequence split-KV `attn_decode_ghq_h256_gqa{4,8}_bs4_i8` for `attn_paged_gate_had_quant`; this plugin adds multi-row (`BQ=2`/`BQ=4`) sparse QSA prefill kernels with inline lockstep block-table merge.

## Implemented Op

Exports **1 op schema / 2 kernel rows** at priority `250`, matching stock Radiance `v2.11.0` ABI 52 `attn_paged_gate_had_quant` with zero schema disagreements (`rad-schemas`: 0 disagree), zero register spills, zero private scratch, and zero waterfall loops. Exports `rad_kernel_chain == 2` for chained split-KV decode/combine (`num_seqs < 32`), while prefill (`num_seqs >= 32`) launches plain unchained kernels so AQL keeps the barrier bit.

| Kernel Row | Op | Target | Role |
|---|---|---|---|
| `attn_qsa_pair_ghq_h256_gqa8_bs4_i8` | `attn_paged_gate_had_quant` | `gqa = 8` (TP1/TP2) | Zero-LDS `BQ = 2` paired-row sparse QSA prefill kernel for `num_seqs >= 32` (`head_dim = 256`, `block_size = 4`, `q_len = 1`, `window = 0`, `kv_dtype = i8`, `group = 128`, `act = sigmoid`). Pairs 2 query rows across 8 GQA heads for 100% 16x16x16 WMMA fill. |
| `attn_qsa_quad_ghq_h256_gqa4_bs4_i8` | `attn_paged_gate_had_quant` | `gqa = 4` (TP4) | Zero-LDS `BQ = 4` quad-row sparse QSA prefill kernel for `num_seqs >= 32`. Packs 4 query rows across 4 GQA heads for 100% 16x16x16 WMMA fill and up to 4x KV HBM reuse. |

Key kernel details:

- Both rows run an inline wave32 register-cached lockstep merge (`__ballot` over 32 cached block IDs per list, refilling every 16 blocks with coalesced 128-byte loads) to deduplicate shared 4-token KV pages for any physical page ID ordering with `0 B` LDS and `0` extra launches.
- Unpacks `int8` K without per-dim scale multiplies (folding `k_scale` once per key in softmax) and loads transposed `int8` V directly with 8x `global_load_tr_b128`, guarding masked slots against uninitialized NaN/Inf scales in partial tail pages.
- Fuses the sigmoid output gate, unnormalized 128-wide FWHT, and symmetric int8 quantization into one launch.
- Falls back to a zero-LDS split-KV plus single-wave combine path for `num_seqs < 32` so low-batch decode keeps all 64 CUs saturated while bounding scratch to at most 31 sequences.

## Usage

Load `libr4d_qwen4_prefill` ahead of `libr4d_qwen4moe`, stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-qwen4-prefill -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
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
