# libr4d_hy4flash

Minimal RDNA 4 (`gfx1201`) out-of-tree delta kernel plugin for Tencent Hy4-flash on stock Radiance `v2.9.0` (plugin ABI 50).

## Role

Stock Radiance `v2.9.0` `libr4d.so`, `libgeneric.so`, and `libavx.so` natively serve all stock Hy4-flash trunk, MLA sink, Engram, iHC, DFly2, indexer, vision, and disk-backed `embed_lookup_q` ops.

`libr4d_hy4flash.so` ships only the 12 ops / 16 base device rows (+ 3 synthesized host-mailbox collective twins = 19 total rows) not served by stock `v2.9.0` on `gfx1201`, with zero band overlap against stock `libr4d.so`, `libgeneric.so`, and `libavx.so` and zero schema disagreements (`rad-schemas`: 0 disagree):

- 16-head and INT8 DSA indexer (`dsa_score_fp8_h16`, `dsa_score_i8`, `dsa_score_i8_h16`, `dsa_query_i8`)
- Hy4-flash i8 latent KV store and sparse page select (`hy4_kv_store_i8`, `hy4_kv_store_streamed_i8`, `hy4_qsa_select_bf16`)
- Fused MLA latent row front (`mla_row_norm_rope_store_bf16`)
- Fused MoE gather plus rotated i8g quantizer (`moe_gather_inv_i8g`)
- Fused cast plus row top-k (`cast_rowtopk_f32`)
- Engram dequant, small-group FP8 quant (`group != 32 && != 128`), and rotated FP8 quant (`dequant_fp8_bf16`, `quant_act_fp8_grp`, `had_quant_act_fp8`)
- 2-rank and 4-rank P2P and host-mailbox AR iHC junctions (`ar_rmsnorm_ihc_junction*`)

## Usage

Load `libr4d_hy4flash` alongside stock `libr4d`, `libgeneric`, `libavx`, `ktqi`, and `spechub` when serving Hy4-flash KTQ models:

```yaml
server:
  kernels: "libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Provenance

Derived from Code000's [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash) kernel set and upstream Radiance `libr4d`, pruned to pure OOT delta units and schema-aligned to stock Radiance `v2.9.0` ABI 50 by keptn42.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
