# hyv4flash_ktq

Output plugin: `architectures/hyv4flash.so` (Plugin ABI 52, stock Radiance `v2.11.0`).
Registers `("hyv4flash", "")`, `("hyv4flash", "ktq")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, and legacy `("hyv4flash", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`.

The empty `""` claim keeps compatibility with legacy Hy4-flash KTQ containers written with `source quant: (none)` and stock BF16/FP8/MXFP4 imports.
The `"ktq"` and legacy `"exl3"` claims handle converted KTQ containers (`quant='exl3'` emits a deprecation note and is removed in `r0.9.0`).

Out-of-tree architecture plugin for **Tencent Hy4-flash** (Tier 3: Good Support).
Supports KTQ routed MoE experts, MLA with sparse QSA/DSA indexer, Engram tables, DFly2 speculation, and BF16 vision/video tower.

## Capabilities and Stock `v2.11.0` Notes

- Builds directly against an installed stock Radiance `v2.11.0` SDK prefix with zero core patches.
- Serves KTQ (`mad` codebook) routed experts via `rad::ktq::MoeQKTQ` (`ktqi.so`), width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` or `RADIANCE_EXPERTS_WHOLE=1` selects whole-expert EP fallback), with whole-expert tier placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`) across TP1, TP2, and TP4.
- Runs on stock Radiance `v2.11.0` with native BF16 vision (`core/mm/processor.cpp`), native Jinja `str.format()` chat templates (thinking and tool calling), DFly2 speculation (gated on `rad_ctx_draft_head`), CAST v3 control vectors (`tgate_row_gates`), and disk-backed or `ktq_hpack` / affine-plane Engram tables (`ngram-placement: disk`).
- Sets `RAD_ARCH_MULTI_INSTANCE`, `chain_pays = RAD_CHAIN_ALWAYS`, `kv_stream_ok = 1`, `control_vector_ok = 1`, and `pf_weight` support.
- Enables `RADIANCE_HY4_ENGRAM_EPS=f32` and `AheadReader` disk read-ahead (`RADIANCE_HY4_ENGRAM_AHEAD=0` disables it) by default.
- Set `mm-max-patches: 0` to disable the vision tower and save VRAM on text-only setups.

## Quick Launch (TP2 on Stock Radiance `v2.11.0`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml) and [`examples/hy4-flash-tp4.yaml`](../../examples/hy4-flash-tp4.yaml):

```bash
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

## Build and Test

```bash
cmake -S . -B build-hy4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-hy4 --target hyv4flash hyv4flash_test hyv4flash_claim_test libr4d_hy4flash_host_test -j
ctest --test-dir build-hy4 -R '^(hyv4flash|libr4d_hy4flash)' -L host --output-on-failure
```

The host suite runs `hyv4flash_test`, `hyv4flash_claim_test`, and `libr4d_hy4flash_host_test`.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)) and **Deadcode and the radiance contributors**.
KTQ integration, whole-expert placement, and stock Radiance `v2.11.0` ABI 52 out-of-tree adaptation by **keptn42**.

## See Also

- [`libr4d_hy4flash`](../libr4d_hy4flash/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
