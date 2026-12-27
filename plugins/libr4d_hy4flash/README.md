# libr4d_hy4flash

Output plugin: `kernels/libr4d_hy4flash.so` (Plugin ABI 53, Radiance `v2.13.0`).

RDNA 4 (`gfx1201`) out-of-tree kernel plugin for Tencent Hy4-flash and Hy4.1-flash.

## Role

`libr4d_hy4flash.so` exposes **21 op schemas and 26 kernel rows** (`24` base device rows plus `2` synthesized host-mailbox collective twins) with zero `rad-schemas` disagreements against stock Radiance `v2.13.0`:

- Pure OOT delta bands (`R4D_PRIO_ONLY = 50`):
  - `16x128` tiled FP8 and INT8 DSA indexer: `dsa_score_fp8_h16`, `dsa_score_i8`, `dsa_score_i8_h16`, `dsa_query_i8`
  - Hy4-flash `i8` (`wht128`) latent KV store and sparse page select: `hy4_kv_store_i8`, `hy4_kv_store_streamed_i8`, `hy4_qsa_select_bf16`
  - Fused MLA latent row front (`kv_dtype` `bf16` / `i8`): `mla_row_norm_rope_store_bf16`
  - Fused MoE gather plus rotated `i8g` quantizer: `moe_gather_inv_i8g`
  - Fused cast plus row top-k: `cast_rowtopk_f32`
  - Engram dequant, small-group FP8 quant (`4 <= group <= 124`, `group != 32`), and rotated FP8 quant: `dequant_fp8_bf16`, `quant_act_fp8_grp`, `had_quant_act_fp8`
  - DFly2.1 fusions: `q_split_rope_bf16`, `silu_mul_split_bf16`, `logits_gemm_k128_scale_add_topk_bf16`
  - 2-rank P2P and host-mailbox AR iHC junctions: `ar_rmsnorm_ihc_junction`, `ar_rmsnorm_ihc_junction_host`
- Upgraded RDNA 4 Hy4/Hy4.1-flash overrides (`R4D_PRIO_HY4 = 600`, above stock `libr4d.so`):
  - `< 32 KiB` LDS (`BQ=2` sliding prefill, `KB=1` 2 WG/CU decode, fused RoPE) MLA sink attention: `mla_attn_paged_sink_bf16`, `mla_attn_sel_sink_bf16`
  - 0-spill rotated `MB=1`/`MB=4` MLA KV projection and 16 KiB LDS-staged `expand_gate` fusions: `mla_project_kv_bf16`, `mla_expand_gate_bf16`, `mla_expand_gate_had_quant_i8g`
  - 32-thread warp-shuffle DFly page selector: `dfly_sel_i32`
  - 4-rank P2P (`link_gate` collective `2`) and host-mailbox AR iHC junctions (`M <= 128`): `ar_rmsnorm_ihc_junction_4rank`, `ar_rmsnorm_ihc_junction_4rank_host`

## Usage

Load `libr4d_hy4flash` alongside stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub` when serving Hy4-flash or Hy4.1-flash KTQ models:

```yaml
server:
  kernels: "libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Build and Test

```bash
cmake -S . -B build-hy4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.13.0-sdk> \
  -DKTQ_BUILD_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build-hy4 --target libr4d_hy4flash libr4d_hy4flash_host_test libr4d_hy4flash_claim_test libr4d_hy4flash_gpu_test -j
ctest --test-dir build-hy4 -R libr4d_hy4flash -L host --output-on-failure
ctest --test-dir build-hy4 -R libr4d_hy4flash_gpu_test --output-on-failure
```

## Provenance

Derived from **Code000**'s [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash), **Deadcode and the radiance contributors**' upstream `libr4d`, and **Pearcenator / gostar and the RadianceTP4-Lab contributors**' [RadianceTP4-Lab](https://github.com/Pearcenator/RadianceTP4-Lab) (Apache-2.0).
Schema-aligned and hardened for RDNA 4 (`gfx1201`) ABI 53 by **keptn42**.

## See Also

- [Hy4-flash Architecture Plugin (`plugins/hyv4flash_ktq/README.md`)](../hyv4flash_ktq/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
