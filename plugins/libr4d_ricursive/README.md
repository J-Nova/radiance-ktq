# libr4d_ricursive

Output plugin: `kernels/libr4d_ricursive.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Ricursive (`Ripple-65B-Preview`) models.

## Role

Stock Radiance `v2.13.0` ships chained DFlash2 conv kernels in `libr4d.so` and `libgeneric.so`.
It lacks `head_dim = 128`, `gqa = 10` paged attention, `dflash_conv_quant_fp8`, and `valres_lerp`.
Its stock `swiglu_clamped_bf16` also gates chaining behind `RADIANCE_DS41_CHAIN=1`.

`libr4d_ricursive.so` exports 5 op schemas and 7 kernel rows with level-2 ABI 53 chaining (`rad_kernel_chain == 2`, cap `M <= 64`).

## Implemented Ops

| Kernel Row | Op | Role |
|---|---|---|
| `attn_window_h128_gqa10_bf16kv`, `attn_window_h128_gqa10_i8kv` | `attn_paged` | Paged attention (`head_dim = 128`, `gqa = 10`, `block_size = 16`) for BF16/i8 KV caches, sliding window, and split-KV decode. |
| `attn_qrow_h128_gqa10_bf16kv`, `attn_qrow_h128_gqa10_i8kv` | `attn_paged_qrow` | Query-row paged attention (`head_dim = 128`, `gqa = 10`) for BF16 and i8 KV caches. |
| `dflash_conv_quant_fp8_t4_g16_bf16` | `dflash_conv_quant_fp8` | Fuses 4-tap DFlash2 convolution and FP8 activation quantization. |
| `valres_lerp_bf16` | `valres_lerp` | Computes FP32-accumulated BF16 value-residual blend `lerp(valres, normed, sigmoid(lambda[0]))`. |
| `swiglu_clamped_bf16` | `swiglu_clamped` | Runs vectorized (`vec8`), unconditionally chained (`M <= 64`) clamped SwiGLU without decode chain breaks. |

## Usage

Load `libr4d_ricursive` ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

See [docs/BUILD.md](../../docs/BUILD.md) for SDK setup and full build options.

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_RICURSIVE=ON
cmake --build build-ricursive --target libr4d_ricursive libr4d_ricursive_host_test libr4d_ricursive_claim_test libr4d_ricursive_gpu_test -j
ctest --test-dir build-ricursive -R libr4d_ricursive -L host --output-on-failure
ctest --test-dir build-ricursive -R libr4d_ricursive_gpu_test --output-on-failure
```

## Provenance

Derived from **Deadcode and the radiance contributors**' upstream `libr4d`, with Ricursive OOT delta kernels, chaining, and vectorized `swiglu_clamped_bf16` by **rkcth** and **keptn42**.

## See Also

- [`ricursive_ktq`](../ricursive_ktq/README.md) | [Serving Example](../../examples/ripple-65b-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
