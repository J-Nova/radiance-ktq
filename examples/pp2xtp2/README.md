# Experimental PP2xTP2 Serving Examples (Opt-In, `v2.9.0`)

These configs run opt-in experimental 2-stage pipeline parallelism (`PP2xTP2`) across 4 GPUs (2 GPUs per stage, `TP2`) using the patched `hugypufy/radiance` (`v2.9.0` + `pp2xtp2` + `draft16` + `batch split ON`) core build and `radiance-ktq` plugins.

Read [`docs/PP2XTP2.md`](../../docs/PP2XTP2.md) before launching. Key requirements:

- Set `RADIANCE_KTQ_PP2XTP2=1` alongside `RADIANCE_PIPE_STAGE=0/2` (Stage 0, `ROCR_VISIBLE_DEVICES=0,1`, port `8080`) and `RADIANCE_PIPE_STAGE=1/2` (Stage 1, `ROCR_VISIBLE_DEVICES=2,3`, port `8081`) sharing the same `RADIANCE_PIPE_SHM` path, fronted by a dual-stage proxy (listen backlog `>= 128` for `c=32`).
- Unmodified stock Radiance `v2.9.0` ignores `RADIANCE_PIPE_STAGE`; use the single-process `examples/*-tp2.yaml` configs on stock `v2.9.0`.
- Keep `mm-max-patches` identical on Stage 0 and Stage 1: omit it (or use matching positive values) for multimodal serving (Stage 0 runs the real vision tower; Stage 1 registers a zero-weight passthrough encoder), or set `mm-max-patches: 0` on both stages for text-only serving. Omit `vision-tower-placement: ram` on Stage 1.
- On the patched `pp2xtp2-2.9.0-draft16` core (`PipeTokens::kDraft = 16`, serial drafter relay, `pipe_remote_drafter`), full depth-15 DFlash1/DFlash2 (`num-speculative-tokens: 15`) and serial MTP/assistant heads (`num-speculative-tokens: 6` with `draft-coupling: on`) run with `batch split ON`. On an unpatched `kDraft = 8` core, cap DFlash2 at `7` and set `0` for DFlash1 and serial MTP.

## Stage Config Pairs

| Model | Stage 0 Config | Stage 1 Config | Kernel Order | Notes |
|---|---|---|---|---|
| Qwen4-35B-A3B KTQ | [`qwen4-35b-a3b-stage0.yaml`](qwen4-35b-a3b-stage0.yaml) | [`qwen4-35b-a3b-stage1.yaml`](qwen4-35b-a3b-stage1.yaml) | `libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libavx,ktqi,spechub` | Layers `0..19` / `20..39`, `tp-wire: exact`, DFlash2 (`num-speculative-tokens: 15`) or serial MTP (`num-speculative-tokens: 6`, `draft-coupling: on`), multimodal Stage-1 passthrough |
| Gemma 4 26B-A4B MoE KTQ | [`gemma4-26b-a4b-stage0.yaml`](gemma4-26b-a4b-stage0.yaml) | [`gemma4-26b-a4b-stage1.yaml`](gemma4-26b-a4b-stage1.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..14` / `15..29`, `tp-wire: wht6`, DFlash1 (`num-speculative-tokens: 15`), multimodal Stage-1 passthrough |
| Gemma 4 31B Dense KTQ | [`gemma4-31b-stage0.yaml`](gemma4-31b-stage0.yaml) | [`gemma4-31b-stage1.yaml`](gemma4-31b-stage1.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..29` / `30..59`, `tp-wire: wht6`, serial assistant head (`num-speculative-tokens: 6`), multimodal Stage-1 passthrough |
| Ripple-65B-Preview KTQ | [`ripple-65b-stage0.yaml`](ripple-65b-stage0.yaml) | [`ripple-65b-stage1.yaml`](ripple-65b-stage1.yaml) | `libr4d_ricursive,libr4d,libavx,ktqi,spechub` | Layers `0..39` / `40..79`, `tp-wire: exact`, DFlash2 (`num-speculative-tokens: 15`) |
| Ling-3.0 / LingSante-3.1-air-VL KTQ | [`ling-air-vl-stage0.yaml`](ling-air-vl-stage0.yaml) | [`ling-air-vl-stage1.yaml`](ling-air-vl-stage1.yaml) | `libr4d_bailing,libr4d,libavx,ktqi,spechub` | Layers `0..20` / `21..41`, `tp-wire: exact`, `kv-cache-dtype: bf16`, multimodal Stage-1 passthrough, optional serial MTP |

## Example Launch

```bash
# Stage 0 (GPUs 0,1)
ROCR_VISIBLE_DEVICES=0,1 RADIANCE_KTQ_PP2XTP2=1 RADIANCE_PIPE_STAGE=0/2 \
  RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
  RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/ripple-65b-stage0.yaml

# Stage 1 (GPUs 2,3)
ROCR_VISIBLE_DEVICES=2,3 RADIANCE_KTQ_PP2XTP2=1 RADIANCE_PIPE_STAGE=1/2 \
  RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
  RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/ripple-65b-stage1.yaml
```
