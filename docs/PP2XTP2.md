# Experimental PP2xTP2 Pipeline Parallelism (WIP)

`PP2xTP2` splits a model into two 2-GPU tensor-parallel (`TP2`) stages across four GPUs:

- **Stage 0 (`0/2`):** Runs on two GPUs (for example `ROCR_VISIBLE_DEVICES=0,1`), owns embeddings, any multimodal encoders, and the first half of trunk layers, then writes hidden states (plus optional Stage-0 drafter taps) to shared memory.
- **Stage 1 (`1/2`):** Runs on two GPUs (for example `ROCR_VISIBLE_DEVICES=2,3`), reads Stage-0 hidden states from shared memory, runs the second half of trunk layers, final norm, logits, and any drafter (DFlash / DFlash2), and returns output tokens.

`radiance-ktq` implements `PP2xTP2` through `common/ktq_arch/rad_pipe_relay.h`, derived from the upstream `hugypufy/radiance` (`pp2xtp2` branch) prototype by `@hugypufy` and `@CyberMonkey`.

## Supported Plugins and Models

| Plugin | Tested Targets | Layer Split (`0/2` / `1/2`) | Stage-0 DFlash Tap Relay | Notes |
|---|---|---|---|---|
| `qwen4_ktq` | `Qwen4-35B-A3B` (`qwen4moe`, `qwen4`) | `0..19` / `20..39` | `0` Stage-0 taps (`[19,23,27,31,35]` all on Stage 1) | Supports both `i8a8h` dense trunk and BF16/KTQ dense trunk; use fixed `num-speculative-tokens: 7` on DFlash2 (`mm-max-patches: 0` on Stage 1). |
| `gemma4_ktq` | `Gemma 4 31B` Dense, `Gemma 4 26B-A4B` MoE | `0..29` / `30..59` (31B), `0..14` / `15..29` (26B) | Packed `x` + Stage-0 taps `[1, 6, 11]` on 26B-A4B DFlash | Explicitly rejects `E2B`/`E4B` (`num_kv_shared_layers > 0`) with `RAD_E_UNSUPPORTED`. Stage 1 skips `vis`/`aud` (`mm-max-patches: 0`). Set `num-speculative-tokens: 0` for DFlash1 (`block_size = 16` > `kDraft = 8`) on unmodified `pp2xtp2` core. |
| `ricursive_ktq` | `Ripple-65B-Preview` (80 layers) | `0..39` / `40..79` | Packed `x` + Stage-0 taps `[1, 20, 39]` | Seeds `value_residual` locally on Stage 1 before consuming Stage 0 hidden states; set `num-speculative-tokens: 7` for DFlash2. |

## Core Requirements and WIP Caveats

1. **`hugypufy/radiance:pp2xtp2` core required for live serving:**
   Live `PP2xTP2` runs two separate `radiance` processes (Stage 0 and Stage 1) coordinated by shared `PipeTokens` (`<RADIANCE_PIPE_SHM>.tok`) and `PipeRelay` (`<RADIANCE_PIPE_SHM>`) behind an HTTP proxy/load-balancer that sends identical requests to both stages and returns Stage 1's responses. Unmodified stock Radiance `v2.6.0` ignores `RADIANCE_PIPE_STAGE`. When `RADIANCE_PIPE_STAGE` is unset, all `radiance-ktq` plugins preserve 100% identical stock `v2.6.0` behavior with zero shared-memory, pinned-memory, or thread overhead.
2. **Use `s/S` (`0/2` and `1/2`), not `start:end`:**
   In `hugypufy/radiance:pp2xtp2`, `Engine::pipe_role()` only parses `s/S` (`0/2` and `1/2`). While `rad_pipe_relay.h` also accepts `start:end` half-open boundary slices for plugin-side unit tests, `start:end` emits a `rad_note` warning and does not activate core `PipeTokens` coordination. Multi-stage `S > 2`, interior slices (`start != 0` and `end != n_layers`), and `tp > 2` (`world > PipeRelay::kReaders = 2`) return `RAD_E_UNSUPPORTED`.
3. **Stage 1 is text-only for Qwen4 and Gemma 4 (`mm-max-patches: 0`):**
   Stage 1 skips vision and audio encoders (`vit`, `vis`, `aud`). Every Stage 1 config for Qwen4 and Gemma 4 MUST set `mm-max-patches: 0` and MUST omit `vision-tower-placement: ram`. If `mm-max-patches > 0` on Stage 1, the plugin emits a `rad_note` reminder and engine encoder scheduling can fail.
4. **Block drafter cap (`PipeTokens::kDraft = 8`, fixed depth-7 DFlash2 vs DFlash1):**
   `hugypufy/radiance:pp2xtp2` caps `PipeTokens` draft blocks at `8` (`num-speculative-tokens <= 7`). DFlash2 drafters support short-block denoising (`rad_drafter_short_block`), so both Stage 0 and Stage 1 configs for `Qwen4-35B-A3B` and `Ripple-65B-Preview` DFlash2 MUST use fixed `num-speculative-tokens: 7` without `draft-coupling: on`, `draft-window: adaptive`, `draft-short-from`, `draft-verify`, `draft-depth0`, or asymmetric `ngram-placement: ram` (and avoid `auto` on 16-block DFlash2, which triggers an `8 vs 15` mismatch in `pipe_plan_step`, and causes `ricursive_ktq` to emit a `rad_note` warning when `max_spec > 8`). Stage 0 omits the drafter (`draft-coupling: on` fails Stage 0 startup with `RAD_E_UNSUPPORTED`), and `pipe_plan_step` requires identical `n_draft` on both stages, so adaptive or asymmetric draft/n-gram options cause `n_draft` divergence. By contrast, DFlash1 (`DFlashDraftModel`, such as Gemma 4 26B-A4B DFlash1 with `block_size = 16`) rejects any `max_spec + 1 != trained` (`7` fails with `RAD_E_UNSUPPORTED`) while `auto` (`15`) exceeds `kDraft = 8`. On unmodified `pp2xtp2` core, DFlash1 containers MUST set `num-speculative-tokens: 0`.
5. **Serial drafter / native MTP gap (`RAD_DRAFT_SERIAL`):**
   `hugypufy/radiance:pp2xtp2` `Engine::pipe_draft_step` forwards only `finish_block_drafter` (DFlash / DFlash2) and ignores `finish_serial_drafter` (used by Qwen4 native 1-layer MTP and Gemma 4 31B assistant/MTP head). On unmodified `pp2xtp2` core, running with a serial drafter causes Stage 1 to schedule `n_spec > 0` while Stage 0 receives `n_draft = 0`. Use a DFlash/DFlash2 container or set `num-speculative-tokens: 0` on unmodified `pp2xtp2` core. (`qwen4_ktq` and `gemma4_ktq` still declare and step serial drafters on Stage 1 for core builds with a `finish_serial_drafter` relay patch.)
6. **Gemma 4 `tree_want` and `trunk_overlap` disabled under PP:**
   `hugypufy/radiance:pp2xtp2` rejects `pipe_role() > 0 && tree_`, so `gemma4_ktq` automatically disables `trunk_overlap` and `tree_want` when `RADIANCE_PIPE_STAGE` is active.
7. **Matching stage schedules:**
   Both Stage 0 and Stage 1 configs MUST share identical `max-model-len`, `max-num-batched-tokens`, `max-num-seqs`, `kv-cache-dtype`, and fixed speculation settings so both engines slice batches and agree on `n_draft` in `pipe_plan_step` identically.

## Environment Variables

See [docs/ENVIRONMENT.md](ENVIRONMENT.md#experimental-pipeline-parallelism-pp2xtp2-commonktq_archrad_pipe_relayh) for the full variable table:

- `RADIANCE_PIPE_STAGE`: Set to `0/2` on Stage 0 and `1/2` on Stage 1 (unset disables PP).
- `RADIANCE_PIPE_SHM`: Shared memory mmap base path (default `/dev/shm/radiance-pipe`; core also opens `<RADIANCE_PIPE_SHM>.tok`).
- `RADIANCE_PIPE_RING`: Ring slot depth in `2..16` (default `4`).
- `RADIANCE_PIPE_SYNC`: Set to `1` to bypass pinned host staging and the helper thread and copy synchronously on the step stream.
- `RADIANCE_PIPE_DEBUG`: Set to `1` to print `PP pipe:` transfer timing telemetry to `stderr`.

## Launch Topology Example (4x RDNA 4)

Run Stage 0 and Stage 1 on the same host (or in separate Docker containers sharing `/dev/shm` via `--ipc=host` or a shared bind mount for `RADIANCE_PIPE_SHM`), then point your dual-stage proxy at ports `8080` and `8081`:

```bash
# Terminal 1: Stage 0 (GPUs 0,1, port 8080)
ROCR_VISIBLE_DEVICES=0,1 \
RADIANCE_PIPE_STAGE=0/2 \
RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
RADIANCE_PIPE_RING=4 \
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/qwen4-35b-a3b-stage0.yaml

# Terminal 2: Stage 1 (GPUs 2,3, port 8081)
ROCR_VISIBLE_DEVICES=2,3 \
RADIANCE_PIPE_STAGE=1/2 \
RADIANCE_PIPE_SHM=/dev/shm/radiance-pipe \
RADIANCE_PIPE_RING=4 \
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  radiance --config examples/pp2xtp2/qwen4-35b-a3b-stage1.yaml
```

See [`examples/pp2xtp2/README.md`](../examples/pp2xtp2/README.md) for all per-model Stage 0 and Stage 1 example configs.
