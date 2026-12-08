# Experimental PP2xTP2 Serving Examples

These configs run experimental 2-stage pipeline parallelism (`PP2xTP2`) across 4 GPUs (2 GPUs per stage, `TP2`) using the `hugypufy/radiance` (`pp2xtp2` branch) core build and `radiance-ktq` plugins.

Read [`docs/PP2XTP2.md`](../../docs/PP2XTP2.md) before launching. Key requirements:

- Launch Stage 0 (`RADIANCE_PIPE_STAGE=0/2`, `ROCR_VISIBLE_DEVICES=0,1`, port `8080`) and Stage 1 (`RADIANCE_PIPE_STAGE=1/2`, `ROCR_VISIBLE_DEVICES=2,3`, port `8081`) as two separate processes sharing the same `RADIANCE_PIPE_SHM` path, fronted by a dual-stage proxy.
- Unmodified stock Radiance `v2.6.0` ignores `RADIANCE_PIPE_STAGE`; use the single-process `examples/*-tp2.yaml` configs on stock `v2.6.0`.
- Stage 1 configs for Qwen4 and Gemma 4 set `mm-max-patches: 0` and omit `vision-tower-placement: ram` (text-only PP on Stage 1).
- On unmodified `hugypufy/radiance:pp2xtp2` core, block drafters are capped at `PipeTokens::kDraft = 8` (`num-speculative-tokens: 7` via DFlash2 short-block denoising). Both Stage 0 and Stage 1 MUST use fixed `num-speculative-tokens: 7` on DFlash2 (`qwen4-35b-a3b`, `ripple-65b`) without `draft-coupling: on`, `draft-window: adaptive`, `draft-short-from`, `draft-verify`, `draft-depth0`, or asymmetric `ngram-placement: ram`: Stage 0 omits the drafter (`draft-coupling: on` fails startup with `RAD_E_UNSUPPORTED`), and `pipe_plan_step` requires identical `n_draft` on both stages. DFlash1 drafters with fixed `block_size = 16` (no `rad_drafter_short_block`) reject `num-speculative-tokens: 7` with `RAD_E_UNSUPPORTED` and exceed `kDraft = 8` at `auto`, so set `num-speculative-tokens: 0` for DFlash1 on unmodified `pp2xtp2` core. Serial drafters (`RAD_DRAFT_SERIAL`, such as Qwen4 native MTP and Gemma 4 31B assistant head) are not forwarded (`num-speculative-tokens: 0` unless using DFlash2).

## Stage Config Pairs

| Model | Stage 0 Config | Stage 1 Config | Kernel Order | Notes |
|---|---|---|---|---|
| Qwen4-35B-A3B KTQ | [`qwen4-35b-a3b-stage0.yaml`](qwen4-35b-a3b-stage0.yaml) | [`qwen4-35b-a3b-stage1.yaml`](qwen4-35b-a3b-stage1.yaml) | `libr4d_qwen4moe,libr4d,libavx,ktqi,spechub` | Layers `0..19` / `20..39`, `tp-wire: exact`, fixed DFlash2 (`num-speculative-tokens: 7`, omit `draft-coupling`, `draft-window: adaptive`, `ngram-placement: ram`), Stage 1 `mm-max-patches: 0` |
| Gemma 4 26B-A4B MoE KTQ | [`gemma4-26b-a4b-stage0.yaml`](gemma4-26b-a4b-stage0.yaml) | [`gemma4-26b-a4b-stage1.yaml`](gemma4-26b-a4b-stage1.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..14` / `15..29`, `tp-wire: wht6`, `num-speculative-tokens: 0` (DFlash1 fixed `block_size = 16` > `PipeTokens::kDraft = 8` on unmodified `pp2xtp2` core; DFlash2 supports `7`), Stage 1 `mm-max-patches: 0` |
| Gemma 4 31B Dense KTQ | [`gemma4-31b-stage0.yaml`](gemma4-31b-stage0.yaml) | [`gemma4-31b-stage1.yaml`](gemma4-31b-stage1.yaml) | Auto-loaded (`server.kernels` omitted) | Layers `0..29` / `30..59`, `tp-wire: wht6`, `num-speculative-tokens: 0` (`RAD_DRAFT_SERIAL` gap on `pp2xtp2` core), Stage 1 `mm-max-patches: 0` |
| Ripple-65B-Preview KTQ | [`ripple-65b-stage0.yaml`](ripple-65b-stage0.yaml) | [`ripple-65b-stage1.yaml`](ripple-65b-stage1.yaml) | `libr4d_ricursive,libr4d,libavx,ktqi,spechub` | Layers `0..39` / `40..79`, `tp-wire: exact`, fixed DFlash2 (`num-speculative-tokens: 7`, `PipeTokens::kDraft = 8`, no `draft-window: adaptive`) |

## Example Launch

```bash
# Stage 0 (GPUs 0,1)
ROCR_VISIBLE_DEVICES=0,1 RADIANCE_PIPE_STAGE=0/2 RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
  RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/ripple-65b-stage0.yaml

# Stage 1 (GPUs 2,3)
ROCR_VISIBLE_DEVICES=2,3 RADIANCE_PIPE_STAGE=1/2 RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
  RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/ripple-65b-stage1.yaml
```
