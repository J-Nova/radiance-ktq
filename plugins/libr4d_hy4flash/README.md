# libr4d_hy4flash

Output plugin: `kernels/libr4d_hy4flash.so` (Plugin ABI 53, stock Radiance `v2.13.0`).

Minimal RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Tencent Hy4-flash and Hy4.1-flash.

## Role

Stock Radiance `v2.13.0` `libr4d.so`, `libgeneric.so`, and `libavx.so` serve the standard trunk, MLA sink, Engram, iHC, DFly2/DFly2.1, indexer, and vision ops.
Stock libraries also serve 4-rank AR iHC junctions and disk-backed `embed_lookup_q`.

`libr4d_hy4flash.so` ships only the **12 op schemas / 15 kernel rows** (`14` base device rows plus `1` synthesized host-mailbox collective twin) that stock `v2.13.0` does not serve on `gfx1201`.
It has zero band overlap against stock `libr4d.so`, `libgeneric.so`, and `libavx.so` and zero schema disagreements (`rad-schemas`: 0 disagree):

- 16-head and INT8 DSA indexer: `dsa_score_fp8_h16`, `dsa_score_i8`, `dsa_score_i8_h16`, `dsa_query_i8`
- Hy4-flash i8 latent KV store and sparse page select: `hy4_kv_store_i8`, `hy4_kv_store_streamed_i8`, `hy4_qsa_select_bf16`
- Fused MLA latent row front: `mla_row_norm_rope_store_bf16`
- Fused MoE gather plus rotated i8g quantizer: `moe_gather_inv_i8g`
- Fused cast plus row top-k: `cast_rowtopk_f32`
- Engram dequant, small-group FP8 quant (`4 <= group <= 124`, `group != 32`), and rotated FP8 quant: `dequant_fp8_bf16`, `quant_act_fp8_grp`, `had_quant_act_fp8`
- 2-rank P2P and host-mailbox AR iHC junctions: `ar_rmsnorm_ihc_junction`, `ar_rmsnorm_ihc_junction_host` (4-rank is served by stock `libr4d.so`)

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

Derived from **Code000**'s [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash) kernel set and **Deadcode and the radiance contributors**' upstream `libr4d`.
Pruned to pure OOT delta units and schema-aligned to stock Radiance `v2.13.0` ABI 53 by **keptn42**.

## See Also

- [Hy4-flash Architecture Plugin (`plugins/hyv4flash_ktq/README.md`)](../hyv4flash_ktq/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
