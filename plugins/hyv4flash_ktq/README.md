# hyv4flash_ktq (`hyv4flash.so`)

Out-of-tree architecture plugin for **Tencent Hy4-flash** (KTQ MoE and dense projections, MLA with sparse QSA/DSA indexer, Engram tables, DFly2 speculation, and vision/video tower) targeting **Radiance `v2.9.0`** (Plugin ABI 50).

## Capabilities and Stock `v2.9.0` Notes

- Builds directly against an installed stock Radiance `v2.9.0` SDK prefix with zero core patches.
- Serves KTQ (`mad` codebook) routed experts via `rad::ktq::MoeQKTQ` (`ktqi.so`): width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` for whole-expert EP fallback), with whole-expert tier placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`) across TP1, TP2, and TP4.
- Works out of the box on stock Radiance `v2.9.0` with native BF16 vision (`core/mm/processor.cpp`), native Jinja `str.format()` chat templates (thinking and tool calling), DFly2 speculation, and disk-backed per-row Engram tables (`ngram-placement: disk` via stock `libavx.so`). No `mm-max-patches: 0` or `override-chat-template` workaround is required.
- Optional: set `mm-max-patches: 0` if you want to disable the vision tower to save VRAM on text-only setups.

## Quick Launch (TP2 on Stock Radiance `v2.9.0`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml):

```bash
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

`RADIANCE_HY4_ENGRAM_EPS=f32` and `AheadReader` disk read-ahead (`RADIANCE_HY4_ENGRAM_AHEAD=0` to disable) are active by default.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)).
KTQ integration, whole-expert placement, and stock Radiance `v2.9.0` ABI 50 out-of-tree adaptation by **keptn42**.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
