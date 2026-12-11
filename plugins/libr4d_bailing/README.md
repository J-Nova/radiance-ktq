# libr4d_bailing

RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Bailing / Ling models on Radiance `v2.9.0` (plugin ABI 50).

## Role

Stock Radiance `v2.9.0` `libr4d.so` natively ships the BF16 WMMA `mla_expand_paged` and `mla_expand_rows` prefill kernels, so those two rows are retired from `libr4d_bailing`.
`libr4d_bailing.so` exports only the ops absent from stock `v2.9.0`, with zero stock kernel overrides and level-2 ABI kernel chaining (`rad_kernel_chain == 2`):

## Implemented Ops

- `router_sigmoid_group_topk_scatter` (`router_sigmoid_group_topk_scatter_f32`, priority `200`, `rad_kernel_chain == 2`): fuses group-limited sigmoid routing (`router_sigmoid_group_topk`), single-workgroup stable counting sort (`moe_scatter` / `moe_scatter_inv`), and optional ungated shared-arm gate fill (`1.0` bf16) into one chained launch for `M * top_k <= 1024`, `n_expert <= 512`, `n_group <= 32`.

All exported rows are stateless (`rad_kernel_concurrent == 1`) and non-collective (`rad_kernel_collective == 0`).

## Usage

Load `libr4d_bailing` alongside stock `libr4d`, `libavx`, `ktqi`, and `spechub`:

```yaml
server:
  kernels: "libr4d_bailing,libr4d,libavx,ktqi,spechub"
```

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
