# libr4d_qwen4moe

Output plugin: `kernels/libr4d_qwen4moe.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

Pure RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Qwen4-35B-A3B and Qwen 4 dense models.

## Role

Stock Radiance `v2.11.0` `libr4d.so` provides Qwen4-35B-A3B QSA paged attention (`head_dim = 256`, `block_size = 4`, `gqa = 8/4` across `bf16`, `i8`, `i4r`, and `i6r` KV caches), `qsa_work_bkey_tail`, LDS-staged `qsa_score_bf16_h16`, DFlash2 sliding-window attention and fused convolutions (`dflash_conv_had_quant_i8g`, `dflash_conv_add_rmsnorm`), and chained BF16 HyperConn (`hc_write`, `hc_read`, `hc_write_read`).

`libr4d_qwen4moe.so` exports **19 op schemas / 23 kernel rows** with zero schema disagreements (`rad-schemas`: 0 disagree) and level-2 ABI 52 kernel chaining (`rad_kernel_chain == 2`). All 18 custom OOT ops avoid stock shadowing; `qsa_score_bf16_h16` provides a Wave32 WMMA alternative for 9..16 heads alongside stock `v2.11.0`'s LDS-staged implementation.

## Implemented Ops

| Kernel Row | Op | Role |
|---|---|---|
| `qsa_score_bf16_h16` | `qsa_score` | Wave32 WMMA 9..16 query-head QSA indexer block score for Qwen 4 dense (`indexer_n_heads = 16`). |
| `gather_hc_write_bf16` | `gather_hc_write` | TP1 fused MoE gather (plus optional sigmoid shared arm) and BF16 HyperConn write. |
| `gather_hc_write_read_bf16` | `gather_hc_write_read` | TP1 fused MoE gather and BF16 HyperConn write-read junction. |
| `ar_hc_write_read_bf16` / `ar_hc_write_read_bf16_host` | `ar_hc_write_read` | TP2 exact-wire P2P and host-mailbox all-reduce plus BF16 HyperConn write-read junction. |
| `ar_gather_hc_write_read_bf16` / `ar_gather_hc_write_read_bf16_host` | `ar_gather_hc_write_read` | TP2 exact-wire P2P and host-mailbox MoE gather, all-reduce, and BF16 HyperConn write-read junction. |
| `router_topk_f32` | `router_topk_f32` | Softmax top-k over f32 router logits (`M <= 65535`, `n_expert <= 512`, `top_k <= 32`) into i32 ids and bf16 weights. |
| `router_topk_scatter_f32` | `router_topk_scatter_f32` | Fused f32-logit top-k selection and stable single-workgroup counting sort (`M * top_k <= 1024`). |
| `router_gemm_topk_scatter_f32` | `router_gemm_topk_scatter_f32` | Fused bf16 router GEMM (plus optional bf16 shared gate), f32-logit top-k, and stable counting sort (`M <= 64`). |
| `hc_enter_f32` | `hc_enter_f32` | Broadcast BF16 embedding into `hc` parallel `f32` HyperConn residual streams (opt-in `f32-residual`). |
| `hc_write_f32` | `hc_write_f32` | Update `f32` HyperConn residual streams (`h[s] += inj[s] * y`) without BF16 narrowing of `h`. |
| `hc_read_f32` | `hc_read_f32` | HyperConn grouped RMSNorm and low-rank gate over `f32` stream `h`: fast LDS decode (`M == 1`), multi-row Form-G decode (`M in 2..8`, reusing `down` across rows), plus vectorized deterministic `M`-independent tiled prefill (`M >= 9`, optional fused `i8`/`e4m3` + FWHT quant). |
| `hc_write_read_f32` | `hc_write_read_f32` | TP1 fused `f32` HyperConn write-read junction (2-launch `aw` fusion at `M == 1`, Form-G multi-row read at `M in 2..8`). |
| `gather_hc_write_f32` | `gather_hc_write_f32` | TP1 fused MoE gather (plus optional sigmoid shared arm) and `f32` HyperConn write. |
| `gather_hc_write_read_f32` | `gather_hc_write_read_f32` | TP1 fused MoE gather and `f32` HyperConn write-read junction. |
| `ar_hc_write_read_f32` / `ar_hc_write_read_f32_host` | `ar_hc_write_read_f32` | TP2 exact-wire P2P and host-mailbox BF16 all-reduce plus `f32` HyperConn write-read junction. |
| `ar_gather_hc_write_read_f32` / `ar_gather_hc_write_read_f32_host` | `ar_gather_hc_write_read_f32` | TP2 exact-wire P2P and host-mailbox MoE gather, BF16 all-reduce, and `f32` HyperConn write-read junction. |
| `ple_gate_f32` | `ple_gate_f32` | PLE dot-product gate with un-narrowed `f32` residual stream `q` (`bf16` `k`/`v`/`gv`/`gvn`). |
| `add_f32_bf16` | `add_f32_bf16` | Elementwise `f32` stream add (`y = f32(a) + bf16_to_f32(b)`) for PLE residual updates. |
| `gather_rows_f32` | `gather_rows_f32` | Gather rows from an `f32` stream into `f32` (`out_dtype=f32`, sparse prefill tail) or `bf16` (`out_dtype=bf16`, native MTP entry narrowing). |

## Usage

Load `libr4d_qwen4moe` (optionally after `libr4d_qwen4_prefill`) ahead of stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DKTQ_BUILD_QWEN4=ON
cmake --build build-qwen4 --target libr4d_qwen4moe libr4d_qwen4moe_host_test libr4d_qwen4moe_claim_test libr4d_qwen4moe_gpu_test -j
ctest --test-dir build-qwen4 -R libr4d_qwen4moe -L host --output-on-failure
ctest --test-dir build-qwen4 -R libr4d_qwen4moe_gpu_test --output-on-failure
```

To run the opt-in `qsa_score_bf16_h16` RDNA 4 A/B latency and parity sweep against stock Radiance `v2.11.0` `libr4d.so`:

```bash
RADIANCE_QWEN4_BENCH_QSA=1 \
RADIANCE_STOCK_LIBR4D=<radiance-v2.11.0-sdk>/share/radiance/kernels/libr4d.so \
  ./build-qwen4/plugins/libr4d_qwen4moe/libr4d_qwen4moe_gpu_test \
  ./build-qwen4/plugins/libr4d_qwen4moe/libr4d_qwen4moe.so
```

## See Also

- [Qwen 4 Architecture Plugin (`plugins/qwen4_ktq/README.md`)](../qwen4_ktq/README.md)
- [Qwen 4 Prefill Kernel Plugin (`plugins/libr4d_qwen4_prefill/README.md`)](../libr4d_qwen4_prefill/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
