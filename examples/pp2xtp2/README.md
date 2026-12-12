# Experimental PP2xTP2 Serving Examples (Opt-In, `v2.9.0`)

These configs run opt-in experimental 2-stage pipeline parallelism (`PP2xTP2`) across 4 GPUs (2 GPUs per stage, `TP2`) using [`codeberg.org/hugypufy/radiance`](https://codeberg.org/hugypufy/radiance) branch `pp2xtp2` (`>= 5872a10f5f`, Radiance `v2.9.0` with `PipeTokens::kDraft = 16` and `batch split ON` integrated) and `radiance-ktq` plugins.

Each model uses **one unified YAML file** shared by Stage 0 and Stage 1 so stage schedules never drift. Read [`docs/PP2XTP2.md`](../../docs/PP2XTP2.md) for architecture details and benchmark results.

## Quick Start (Docker Compose, Recommended)

One command starts Stage 0 (`0/2` on GPUs `0,1`), waits for `/health`, starts Stage 1 (`1/2` on GPUs `2,3`) sharing `/dev/shm` via `ipc: service:stage0`, and exposes the OpenAI-compatible API through [`tools/pp2_proxy.py`](../../tools/pp2_proxy.py) on `http://127.0.0.1:8000/v1`:

```bash
MODEL_CONFIG=qwen4-35b-a3b.yaml \
MODELS_DIR=/path/to/rad-models \
OOT_DIR=/path/to/radiance-ktq-plugins \
PP2_CORE_IMAGE=hugypufy/radiance:pp2xtp2-2.9.0 \
  docker compose -f examples/pp2xtp2/docker-compose.yml up
```

Verify readiness once both stages finish loading:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
```

## Quick Start (Bare Metal)

If you run a local patched `radiance` binary without Docker, [`run_pp2xtp2.sh`](run_pp2xtp2.sh) renders loopback ports (`8080` / `8081`) from the same single YAML and starts Stage 0, Stage 1, and `tools/pp2_proxy.py` (`:8000`):

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  bash examples/pp2xtp2/run_pp2xtp2.sh examples/pp2xtp2/qwen4-35b-a3b.yaml
```

## Unified Model Configs

| Model | Unified Config | Kernel Order | Notes |
|---|---|---|---|
| Qwen4-35B-A3B KTQ | [`qwen4-35b-a3b.yaml`](qwen4-35b-a3b.yaml) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libavx,ktqi,spechub` | Layers `0..19` / `20..39`, `tp-wire: exact`, DFlash2 (`num-speculative-tokens: 15`) or serial MTP (`num-speculative-tokens: 6`, `draft-coupling: on`), multimodal Stage-1 passthrough |
| Gemma 4 26B-A4B MoE KTQ | [`gemma4-26b-a4b.yaml`](gemma4-26b-a4b.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..14` / `15..29`, `tp-wire: wht6`, DFlash1 (`num-speculative-tokens: 15`), multimodal Stage-1 passthrough |
| Gemma 4 31B Dense KTQ | [`gemma4-31b.yaml`](gemma4-31b.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..29` / `30..59`, `tp-wire: wht6`, serial assistant head (`num-speculative-tokens: 6`), multimodal Stage-1 passthrough |
| Ripple-65B-Preview KTQ | [`ripple-65b.yaml`](ripple-65b.yaml) | `libr4d_ricursive,libr4d,libavx,ktqi,spechub` | Layers `0..39` / `40..79`, `tp-wire: exact`, DFlash2 (`num-speculative-tokens: 15`) |
| Ling-3.0 / LingSante-3.1-air-VL KTQ | [`ling-air-vl.yaml`](ling-air-vl.yaml) | `libr4d_bailing,libr4d,libavx,ktqi,spechub` | Layers `0..20` / `21..41`, `tp-wire: exact`, `kv-cache-dtype: bf16`, multimodal Stage-1 passthrough, optional serial MTP |

## Important Notes

- Unmodified stock Radiance `v2.9.0` ignores `RADIANCE_PIPE_STAGE`; use the single-process `examples/*-tp2.yaml` configs on stock `v2.9.0`.
- Multimodal serving works automatically with the single YAML: Stage 0 runs the real BF16 vision tower and Stage 1 registers a zero-weight passthrough encoder. Uncomment `mm-max-patches: 0` in the unified YAML for text-only serving.
- On `hugypufy/radiance` branch `pp2xtp2` (`>= 5872a10f5f`), full depth-15 DFlash1/DFlash2 and serial MTP/assistant heads run natively with `batch split ON`, and `tools/pp2_proxy.py` drains both stages to EOF on client hang-ups so aborted streams never stall Stage 0. On older `kDraft = 8` builds, cap DFlash2 at `7` and set `0` for DFlash1 and serial MTP.
