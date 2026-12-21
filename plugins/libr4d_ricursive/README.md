# libr4d_ricursive

Output plugin: `kernels/libr4d_ricursive.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

Minimal RDNA 4 (`gfx12`) out-of-tree delta kernel plugin for Ricursive (`Ripple-65B-Preview`) models.

## Role

Stock Radiance `v2.11.0` ships chained `dflash_conv_had_quant_i8g` and `dflash_conv_add_rmsnorm` for `taps` in `{2, 4}` in `libr4d.so`, and chained 4-tap `dflash_conv` (`dflash_conv_t4_g16_bf16`) in `libgeneric.so`.
It does not ship `head_dim = 128`, `gqa = 10` paged and sliding-window attention kernels, `dflash_conv_quant_fp8`, or `valres_lerp`, and its stock `libgeneric.so` `swiglu_clamped_bf16` gates chaining behind `RADIANCE_DS41_CHAIN=1` (unchained by default).

`libr4d_ricursive.so` exports **5 op schemas / 7 kernel rows** with level-2 ABI 52 kernel chaining (`rad_kernel_chain == 2`, chain cap `M <= 64`) and zero schema disagreements (`rad-schemas`: 0 disagree).

## Implemented Ops

| Kernel Row | Op | Role |
|---|---|---|
| `attn_window_h128_gqa10_bf16kv`, `attn_window_h128_gqa10_i8kv` | `attn_paged` | `head_dim = 128`, `gqa = 10`, `block_size = 16`, BF16 query, BF16 and `i8` KV caches, `causal` in `{0, 1}`, `window >= 0` (`0`, `1024`, `4096`) with SWA interior fast path, ragged `cu_seqlens`, and split-KV decode. |
| `attn_qrow_h128_gqa10_bf16kv`, `attn_qrow_h128_gqa10_i8kv` | `attn_paged_qrow` | Query-row paged attention variant for `head_dim = 128`, `gqa = 10` on BF16 and `i8` KV caches. |
| `dflash_conv_quant_fp8_t4_g16_bf16` | `dflash_conv_quant_fp8` | Fused 4-tap DFlash2 conv plus FP8 activation quantization. |
| `valres_lerp_bf16` | `valres_lerp` | BF16 value-residual blend `lerp(valres, normed, sigmoid(lambda[0]))` accumulated in FP32 with round-to-nearest-even output. |
| `swiglu_clamped_bf16` | `swiglu_clamped` | Unconditionally chained (`M <= 64`) and vectorized (`vec8`) asymmetrically clamped SwiGLU (`silu(min(gate, limit)) * clamp(up, -limit, limit)`), avoiding 80 AQL chain breaks per decode step under default config. |

## Usage

Load `libr4d_ricursive` ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_ricursive,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-ricursive -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_RICURSIVE=ON
cmake --build build-ricursive --target libr4d_ricursive libr4d_ricursive_host_test libr4d_ricursive_claim_test libr4d_ricursive_gpu_test -j
ctest --test-dir build-ricursive -R libr4d_ricursive -L host --output-on-failure
ctest --test-dir build-ricursive -R libr4d_ricursive_gpu_test --output-on-failure
```

## Provenance

Derived from **Deadcode and the radiance contributors**' upstream `libr4d`, with Ricursive OOT delta kernels, chaining, and vectorized `swiglu_clamped_bf16` by **rkcth** and **keptn42**.

## See Also

- [Ricursive Architecture Plugin (`plugins/ricursive_ktq/README.md`)](../ricursive_ktq/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
