# libr4d_hy4flash

Minimal RDNA4 (`gfx12`) out-of-tree kernel plugin for Tencent Hy4-flash on stock Radiance `v2.6.0` (plugin ABI 48).

## Role

Stock Radiance `v2.6.0` does not ship the Hy4-flash MLA sink, sparse QSA/DSA indexer, Engram, iHC, DFly2, or chained quantisation kernels.
`libr4d_hy4flash.so` packages those kernels cleanly as an out-of-tree plugin built against the stock Radiance `v2.6.0` SDK. It coexists with `ktqi.so` and stock `libr4d.so` and `libavx.so` with zero schema disagreements (`rad-schemas`: 0 disagree).

## Usage

`libr4d_hy4flash` is a delta kernel plugin that relies on stock `libr4d` for standard GEMM, IQR, sampler, and routing ops. Load `libr4d_hy4flash` ahead of `libr4d`, `libavx`, `ktqi`, and `spechub` when serving Hy4-flash KTQ (or legacy EXL3-V3) models:

```yaml
server:
  kernels: "libr4d_hy4flash,libr4d,libgeneric,libavx,ktqi,spechub"
```

## Provenance

Derived from Code000's [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash) kernel set and upstream Radiance `libr4d`, pruned to Hy4-flash units and schema-aligned to stock Radiance `v2.6.0` ABI 48 by keptn42.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
