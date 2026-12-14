# libr4d_qwen4moe

Output plugin: `kernels/libr4d_qwen4moe.so` (Plugin ABI 50, stock Radiance `v2.9.0`).

Pure RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Qwen4-35B-A3B and Qwen4 dense models.

## Role

Stock Radiance `v2.9.0` `libr4d.so` natively provides Qwen4-35B-A3B QSA paged attention (`head_dim = 256`, `block_size = 4`, `gqa = 8/4` across `bf16`, `i8`, `i4r`, and `i6r` KV caches), `qsa_work_bkey_tail`, DFlash2 sliding-window attention and fused convolutions (`dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`), and chained BF16 HyperConn (`hc_write`, `hc_read`, `hc_write_read`).

`libr4d_qwen4moe.so` exports only the **8 op schemas / 10 kernel rows** absent from stock `v2.9.0`, with zero stock kernel overrides, zero schema disagreements (`rad-schemas`: 0 disagree), and level-2 ABI 50 kernel chaining (`rad_kernel_chain == 2`).

## Implemented Ops

| Kernel Row | Op | Role |
|---|---|---|
| `qsa_score_bf16_h16` | `qsa_score` | 9..16 query-head QSA indexer block score for Qwen4 dense (`indexer_n_heads = 16`; stock caps at 8 heads). |
| `gather_hc_write_bf16` | `gather_hc_write` | TP1 fused MoE gather (plus optional sigmoid shared arm) and BF16 HyperConn write. |
| `gather_hc_write_read_bf16` | `gather_hc_write_read` | TP1 fused MoE gather and BF16 HyperConn write-read junction. |
| `ar_hc_write_read_bf16` / `ar_hc_write_read_bf16_host` | `ar_hc_write_read` | TP2 exact-wire P2P and host-mailbox all-reduce plus BF16 HyperConn write-read junction. |
| `ar_gather_hc_write_read_bf16` / `ar_gather_hc_write_read_bf16_host` | `ar_gather_hc_write_read` | TP2 exact-wire P2P and host-mailbox MoE gather, all-reduce, and BF16 HyperConn write-read junction. |
| `router_topk_f32` | `router_topk_f32` | Softmax top-k over f32 router logits (`M <= 65535`, `n_expert <= 512`, `top_k <= 32`) into i32 ids and bf16 weights. |
| `router_topk_scatter_f32` | `router_topk_scatter_f32` | Fused f32-logit top-k selection and stable single-workgroup counting sort (`M * top_k <= 1024`). |
| `router_gemm_topk_scatter_f32` | `router_gemm_topk_scatter_f32` | Fused bf16 router GEMM (plus optional bf16 shared gate), f32-logit top-k, and stable counting sort (`M <= 64`). |

## Usage

Load `libr4d_qwen4moe` (optionally after `libr4d_qwen4_prefill`) ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_QWEN4=ON
cmake --build build-qwen4 --target libr4d_qwen4moe libr4d_qwen4moe_host_test libr4d_qwen4moe_claim_test libr4d_qwen4moe_gpu_test -j
ctest --test-dir build-qwen4 -R libr4d_qwen4moe -L host --output-on-failure
ctest --test-dir build-qwen4 -R libr4d_qwen4moe_gpu_test --output-on-failure
```

## See Also

- [Qwen 4 Architecture Plugin (`plugins/qwen4_ktq/README.md`)](../qwen4_ktq/README.md)
- [Qwen 4 Prefill Kernel Plugin (`plugins/libr4d_qwen4_prefill/README.md`)](../libr4d_qwen4_prefill/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
