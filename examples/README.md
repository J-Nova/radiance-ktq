# Ready-to-Use Serving Examples

Copy the YAML file for your model family, update the `model:` path (and `tp:` / `max-model-len:` for your GPUs), and run stock Radiance `v2.4.1` with `RADIANCE_HOME` pointing to your installed `radiance-exl3-oot` plugin directory.

| File | Model Family | Kernel Order | Notes |
|---|---|---|---|
| `hy4-flash-tp2.yaml` | Tencent Hy4-flash EXL3 | `libr4d_hy4flash,libavx,exl3i` | Set `RADIANCE_HY4_ENGRAM_EPS=f32`; requires `expert-profile` + `ngram-placement: ram` |
| `qwen35-moe-tp2.yaml` | Qwen3.5 MoE / Ornith EXL3 | `libr4d,libavx,exl3i` | Works on TP1/TP2/TP4 with MTP or DFlash2 drafters and vision tower |
| `gemma4-tp2.yaml` | Gemma 4 Dense / 26B-A4B MoE EXL3 | `libr4d,libavx,exl3i` | Preserves BF16 vision and audio towers |
| `ling-air-vl-tp2.yaml` | Ling-3.0 / LingSante Air VL EXL3 | `libr4d,libavx,exl3i` | Supports TP2, serial MTP, and Air VL vision tower |
| `nemotronh-tp2.yaml` | Nemotron-H / Bolt 74B-A9B EXL3 | `libr4d,libavx,exl3i` | Hybrid Mamba2 + Attention + MoE (`moe_exl3_up`) |

## Example Launch (Hy4-flash EXL3)

```bash
RADIANCE_HY4_ENGRAM_EPS=f32 \
RADIANCE_HOME=/path/to/radiance_home \
  radiance --config examples/hy4-flash-tp2.yaml
```
