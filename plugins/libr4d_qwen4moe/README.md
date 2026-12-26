# libr4d_qwen4moe

Output plugin: `kernels/libr4d_qwen4moe.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

This pure RDNA 4 (`gfx1201`) delta kernel plugin supports Qwen4-35B-A3B and Qwen 4 dense models.

## Role

Stock Radiance `v2.13.0` `libr4d.so` provides base QSA attention, DFlash2 attention and convs, and BF16 HyperConn kernels.
It also provides `qsa_work_bkey_tail` and LDS-staged `qsa_score_bf16_h16`.

`libr4d_qwen4moe.so` exports 19 op schemas and 23 kernel rows with zero schema disagreements.
It supports level-2 ABI 53 kernel chaining (`rad_kernel_chain == 2`).
All 18 custom OOT ops avoid shadowing stock ops.
`qsa_score_bf16_h16` adds a Wave32 WMMA alternative for 9 to 16 heads alongside stock `libr4d.so`.

## Implemented Ops

| Kernel Row | Op | Role |
|---|---|---|
| `qsa_score_bf16_h16` | `qsa_score` | Wave32 WMMA 9..16 head QSA indexer block score for Qwen 4 dense (`indexer_n_heads = 16`). |
| `gather_hc_write_bf16` | `gather_hc_write` | TP1 fused MoE gather (with optional sigmoid shared arm) and BF16 HyperConn write. |
| `gather_hc_write_read_bf16` | `gather_hc_write_read` | TP1 fused MoE gather and BF16 HyperConn write-read junction. |
| `ar_hc_write_read_bf16` / `ar_hc_write_read_bf16_host` | `ar_hc_write_read` | TP2 P2P and host-mailbox all-reduce plus BF16 HyperConn write-read junction. |
| `ar_gather_hc_write_read_bf16` / `ar_gather_hc_write_read_bf16_host` | `ar_gather_hc_write_read` | TP2 P2P and host-mailbox MoE gather, all-reduce, and BF16 HyperConn write-read junction. |
| `router_topk_f32` | `router_topk_f32` | Softmax top-k over f32 router logits (`M <= 65535`, `n_expert <= 512`, `top_k <= 32`). |
| `router_topk_scatter_f32` | `router_topk_scatter_f32` | Fused f32-logit top-k selection and stable single-workgroup counting sort (`M * top_k <= 1024`). |
| `router_gemm_topk_scatter_f32` | `router_gemm_topk_scatter_f32` | Fused bf16 router GEMM, f32-logit top-k, and stable counting sort (`M <= 64`). |
| `hc_enter_f32` | `hc_enter_f32` | Broadcast BF16 embedding into `hc` parallel `f32` HyperConn residual streams (`f32-residual`). |
| `hc_write_f32` | `hc_write_f32` | Update `f32` HyperConn residual streams without BF16 narrowing (`h[s] += inj[s] * y`). |
| `hc_read_f32` | `hc_read_f32` | HyperConn grouped RMSNorm and low-rank gate over `f32` streams across decode and tiled prefill. |
| `hc_write_read_f32` | `hc_write_read_f32` | TP1 fused `f32` HyperConn write-read junction for decode (`M <= 8`). |
| `gather_hc_write_f32` | `gather_hc_write_f32` | TP1 fused MoE gather (with optional sigmoid shared arm) and `f32` HyperConn write. |
| `gather_hc_write_read_f32` | `gather_hc_write_read_f32` | TP1 fused MoE gather and `f32` HyperConn write-read junction. |
| `ar_hc_write_read_f32` / `ar_hc_write_read_f32_host` | `ar_hc_write_read_f32` | TP2 P2P and host-mailbox BF16 all-reduce plus `f32` HyperConn write-read junction. |
| `ar_gather_hc_write_read_f32` / `ar_gather_hc_write_read_f32_host` | `ar_gather_hc_write_read_f32` | TP2 P2P and host-mailbox MoE gather, BF16 all-reduce, and `f32` HyperConn write-read junction. |
| `ple_gate_f32` | `ple_gate_f32` | PLE dot-product gate with un-narrowed `f32` residual stream `q`. |
| `add_f32_bf16` | `add_f32_bf16` | Elementwise `f32` stream add (`y = f32(a) + bf16_to_f32(b)`) for PLE updates. |
| `gather_rows_f32` | `gather_rows_f32` | Gather rows from an `f32` stream into `f32` (prefill tail) or `bf16` (MTP entry). |

## Usage

Load `libr4d_qwen4moe` ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_QWEN4=ON
cmake --build build-qwen4 --target libr4d_qwen4moe libr4d_qwen4moe_host_test libr4d_qwen4moe_claim_test libr4d_qwen4moe_gpu_test -j
ctest --test-dir build-qwen4 -R libr4d_qwen4moe -L host --output-on-failure
ctest --test-dir build-qwen4 -R libr4d_qwen4moe_gpu_test --output-on-failure
```

Run the opt-in `qsa_score_bf16_h16` A/B sweep against stock Radiance `v2.13.0` `libr4d.so`:

```bash
RADIANCE_QWEN4_BENCH_QSA=1 \
RADIANCE_STOCK_LIBR4D=<radiance-v2.13.0-sdk>/share/radiance/kernels/libr4d.so \
  ./build-qwen4/plugins/libr4d_qwen4moe/libr4d_qwen4moe_gpu_test \
  ./build-qwen4/plugins/libr4d_qwen4moe/libr4d_qwen4moe.so
```

## See Also

- [Qwen 4 Architecture Plugin (`plugins/qwen4_ktq/README.md`)](../qwen4_ktq/README.md)
- [Qwen 4 Prefill Kernel Plugin (`plugins/libr4d_qwen4_prefill/README.md`)](../libr4d_qwen4_prefill/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
