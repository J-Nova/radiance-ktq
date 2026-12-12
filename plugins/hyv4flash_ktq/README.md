# hyv4flash_ktq

Output plugin: `architectures/hyv4flash.so` (Plugin ABI 50, stock Radiance `v2.9.0`, registers `("hyv4flash", "")`, `("hyv4flash", "ktq")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, and `("hyv4flash", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`).

The unquantised `""` claim preserves compatibility with legacy Hy4-flash KTQ containers written with `source quant: (none)` as well as stock BF16/FP8/MXFP4 imports, while the explicit `"ktq"` and `"exl3"` claims support newly converted KTQ containers and prepare for later retirement of the stock `hyv4flash.so` shadow.

Out-of-tree architecture plugin for **Tencent Hy4-flash** (Tier 4 WIP -> Tier 3): KTQ routed MoE experts, MLA with sparse QSA/DSA indexer, Engram tables, DFly2 speculation, and BF16 vision/video tower.

## Capabilities and Stock `v2.9.0` Notes

- Builds directly against an installed stock Radiance `v2.9.0` SDK prefix with zero core patches.
- Serves KTQ (`mad` codebook) routed experts via `rad::ktq::MoeQKTQ` (`ktqi.so`): width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` or `RADIANCE_EXPERTS_WHOLE=1` for whole-expert EP fallback), with whole-expert tier placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`) across TP1, TP2, and TP4.
- Works out of the box on stock Radiance `v2.9.0` with native BF16 vision (`core/mm/processor.cpp`), native Jinja `str.format()` chat templates (thinking and tool calling), DFly2 speculation, and disk-backed per-row Engram tables (`ngram-placement: disk` via stock `libavx.so`). No `mm-max-patches: 0` or `override-chat-template` workaround is required.
- Sets `RAD_ARCH_MULTI_INSTANCE`, `chain_pays = RAD_CHAIN_ALWAYS`, `kv_stream_ok = 1`, `control_vector_ok = 1`, and `pf_weight` support.
- `RADIANCE_HY4_ENGRAM_EPS=f32` and `AheadReader` disk read-ahead (`RADIANCE_HY4_ENGRAM_AHEAD=0` to disable) are active by default.
- Optional: set `mm-max-patches: 0` if you want to disable the vision tower to save VRAM on text-only setups.

## Quick Launch (TP2 on Stock Radiance `v2.9.0`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml) and [`examples/hy4-flash-tp4.yaml`](../../examples/hy4-flash-tp4.yaml):

```bash
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

## Build and Test

```bash
cmake -S . -B build-hy4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.9.0-sdk> \
  -DKTQ_BUILD_HIP=OFF -DKTQ_BUILD_KERNELS=OFF -DKTQ_BUILD_QUANT=OFF -DKTQ_BUILD_QWEN4=OFF \
  -DKTQ_BUILD_QWEN35=OFF -DKTQ_BUILD_GEMMA4=OFF -DKTQ_BUILD_BAILING=OFF \
  -DKTQ_BUILD_NEMOTRONH=OFF -DKTQ_BUILD_RICURSIVE=OFF -DKTQ_BUILD_HY4=ON
cmake --build build-hy4 -j
ctest --test-dir build-hy4 -L host --output-on-failure
```

The host suite runs `hyv4flash_test`, `hyv4flash_claim_test`, `hy4_ngram_host_test`, and `libr4d_hy4flash_host_test`.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)).
KTQ integration, whole-expert placement, and stock Radiance `v2.9.0` ABI 50 out-of-tree adaptation by **keptn42**.

## See Also

- [Hy4-flash Delta Kernel Plugin (`plugins/libr4d_hy4flash/README.md`)](../libr4d_hy4flash/README.md)
- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
