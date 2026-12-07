# hyv4flash_ktq (`hyv4flash.so`)

Out-of-tree architecture plugin for **Tencent Hy4-flash** (KTQ MoE and dense projections, MLA with sparse QSA/DSA indexer, Engram tables, DFly2 speculation, and vision/video tower) targeting **Radiance `v2.6.0`** (Plugin ABI 48).

## Capabilities and Stock `v2.6.0` Notes

- Builds directly against an installed stock Radiance `v2.6.0` SDK prefix with zero core patches.
- Serves KTQ (`mad` codebook) routed experts via `rad::ktq::MoeQKTQ` (`ktqi.so`): width-sharded across TP2/TP4 by default (`RADIANCE_HY4_EXPERTS_WHOLE=1` for whole-expert EP fallback), with whole-expert tier placement (`expert-profile`, `expert-pin-top`, `host-pool-mib`) across TP1, TP2, and TP4.
- **Stock Radiance `v2.6.0` core gaps:**
  1. Stock `v2.6.0` `core/text/minja` does not implement Python `str.format()`. Pass `override-chat-template: examples/hy4-chat-template.jinja` (identical output using Jinja `~` concatenation) to enable `/v1/chat/completions`, thinking, and tool calling.
  2. Stock `v2.6.0` `core/mm/processor.cpp` does not yet include the Hy4 vision processor (and ABI 48 has no vision-processor plugin hook). Pass `mm-max-patches: 0` on stock `v2.6.0` for text serving. Full Hy4 image and video serving requires upstream Hy4 vision processor support in Radiance core (or Code000's `RadianceHy4Flash` binary).

## Quick Launch (TP2 on Stock Radiance `v2.6.0`)

See [`examples/hy4-flash-tp2.yaml`](../../examples/hy4-flash-tp2.yaml):

```bash
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```

`RADIANCE_HY4_ENGRAM_EPS=f32` and `AheadReader` disk read-ahead (`RADIANCE_HY4_ENGRAM_AHEAD=0` to disable) are active by default.

## Provenance

Original Hy4-flash architecture plugin and kernel foundation by **Code000** ([RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash)).
KTQ integration, whole-expert placement, and stock Radiance `v2.6.0` ABI 48 out-of-tree adaptation by **keptn42**.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md)
- [Environment Variables (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md)
- [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
