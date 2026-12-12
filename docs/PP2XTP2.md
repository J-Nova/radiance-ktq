# Experimental PP2xTP2 Pipeline Parallelism (Opt-In)

`PP2xTP2` splits a model into two 2-GPU tensor-parallel (`TP2`) stages across four GPUs:

- **Stage 0 (`0/2`):** Runs on two GPUs (for example `ROCR_VISIBLE_DEVICES=0,1`), owns embeddings, any multimodal encoders, and the first half of trunk layers, then writes hidden states (plus optional Stage-0 drafter taps) to shared memory.
- **Stage 1 (`1/2`):** Runs on two GPUs (for example `ROCR_VISIBLE_DEVICES=2,3`), reads Stage-0 hidden states from shared memory, runs the second half of trunk layers, final norm, logits, and any drafter (DFlash, DFlash2, or serial MTP/assistant head), and returns output tokens.

`radiance-ktq` implements `PP2xTP2` as an explicit **opt-in** feature through `common/ktq_arch/rad_pipe_relay.h`, derived from the upstream `hugypufy/radiance` (`pp2xtp2` branch) prototype by `@hugypufy` and `@CyberMonkey`, targeting Radiance `v2.9.0` (Plugin ABI 50).

## Opt-In Gate (Build-Time and Runtime)

`PP2xTP2` never activates by accident on standard stock Radiance deployments:

1. **Build-time CMake option:** `-DKTQ_ENABLE_PP2XTP2=ON` (default `ON` in release builds; pass `-DKTQ_ENABLE_PP2XTP2=OFF` to compile out runtime activation so any `RADIANCE_PIPE_STAGE` returns `RAD_E_UNSUPPORTED`).
2. **Runtime opt-in variable:** `RADIANCE_KTQ_PP2XTP2=1` MUST be set alongside `RADIANCE_PIPE_STAGE=0/2` or `1/2`. If `RADIANCE_PIPE_STAGE` is unset, all plugins execute the stock single-process path with zero shared-memory, pinned-memory, or thread overhead. If `RADIANCE_PIPE_STAGE` is set without `RADIANCE_KTQ_PP2XTP2=1`, plugins return `RAD_E_UNSUPPORTED`.

## Supported Plugins and Models

| Plugin | Targets | Layer Split (`0/2` / `1/2`) | Stage-0 DFlash Tap Relay | Notes |
|---|---|---|---|---|
| `qwen4_ktq` | `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` (`qwen4exp`) | `0..19` / `20..39` (40L), `0..23` / `24..47` (48L) | `0` Stage-0 taps (`[19,23,27,31,35]` all on Stage 1) | Supports `i8a8h` and BF16/KTQ dense trunks, DFlash2 (`num-speculative-tokens: 15`), native serial MTP (`num-speculative-tokens: 6`, `draft-coupling: on`), and multimodal image/video via Stage-1 zero-weight passthrough encoder. |
| `gemma4_ktq` | `Gemma 4 31B` Dense, `Gemma 4 26B-A4B` MoE | `0..29` / `30..59` (31B), `0..14` / `15..29` (26B) | Packed `x` + Stage-0 taps `[1, 6, 11]` on 26B-A4B DFlash | Rejects `E2B`/`E4B` (`num_kv_shared_layers > 0`) with `RAD_E_UNSUPPORTED`. Supports 26B-A4B DFlash1 (`num-speculative-tokens: 15`), 31B serial assistant head (`num-speculative-tokens: 6`), and multimodal image/video with bidirectional vision spans across both stages. |
| `ricursive_ktq` | `Ripple-65B-Preview` (80 layers) | `0..39` / `40..79` | Packed `x` + Stage-0 taps `[1, 20, 39]` | Seeds `value_residual` locally on Stage 1 before consuming Stage 0 hidden states; supports full DFlash2 (`num-speculative-tokens: 15`) on patched `pp2xtp2-2.9.0-draft16` core. |
| `bailing_ktq` | `Ling-3.0-flash-Sante`, `LingSante-3.1-air-VL`, `Ling-3.2-air` | `0..20` / `21..41` (42L) | None (native serial MTP on Stage 1) | Closes Stage 0 exit residual in place before `pipe_produce(b_x)`. Vision tower runs on Stage 0 with zero-weight Stage-1 passthrough encoder; native serial MTP runs on Stage 1 (`kv-cache-dtype: bf16`). |

## Core Requirements (`hugypufy/radiance` `pp2xtp2` on `v2.9.0`)

1. **`hugypufy/radiance` (`pp2xtp2` branch `>= 5872a10f5f`, `v2.9.0`, ABI 50) required for live serving:**
   Live `PP2xTP2` runs two `radiance` processes (Stage 0 and Stage 1) coordinated by shared `PipeTokens` (`<RADIANCE_PIPE_SHM>.tok`) and `PipeRelay` (`<RADIANCE_PIPE_SHM>`) behind [`tools/pp2_proxy.py`](../tools/pp2_proxy.py). Build the core binary or image directly from [`codeberg.org/hugypufy/radiance`](https://codeberg.org/hugypufy/radiance) branch `pp2xtp2` (`>= 5872a10f5f`), which already integrates Radiance `v2.9.0` plus both `PipeTokens::kDraft = 16` / serial drafter relay and `Config::pipe_remote_drafter` (`batch split ON` with speculation). Unmodified stock Radiance `v2.9.0` ignores `RADIANCE_PIPE_STAGE`. When `RADIANCE_PIPE_STAGE` is unset, all `radiance-ktq` plugins execute the stock `v2.9.0` path with zero shared-memory, pinned-memory, or thread overhead.
2. **Depth-15 DFlash and serial MTP relay (`PipeTokens::kDraft = 16`, integrated in `5872a10f5f`):**
   `PipeTokens::kDraft = 16` and `RAD_DRAFT_SERIAL` relay unlock full depth-15 DFlash1/DFlash2 (`num-speculative-tokens: 15`) and serial MTP/assistant heads (`num-speculative-tokens: 6` with `draft-coupling: on`) across all plugins. On older `kDraft = 8` builds, cap DFlash2 at `num-speculative-tokens: 7` and set `num-speculative-tokens: 0` for DFlash1 and serial MTP.
3. **Stage-0 `batch split ON` with Stage-1 speculation (`Config::pipe_remote_drafter`, integrated in `5872a10f5f`):**
   Probing `RadArchProbe::draft_depth > 0` sets `Config::pipe_remote_drafter`, keeping 2-group microbatch decode pipelining (`batch split on`) active on Stage 0 when Stage 1 runs a speculative drafter (`+16%` to `+24%` higher batched decode throughput).
4. **Client hang-up drain protection (`tools/pp2_proxy.py`):**
   In the `pp2xtp2` core prototype, cancelling Stage 1 mid-stream without Stage 0 stalls Stage 0 for 60 seconds waiting for `PipeTokens`. `tools/pp2_proxy.py` catches downstream client disconnects (`BrokenPipeError` / `ConnectionResetError`) and drains both Stage 0 and Stage 1 responses to EOF in lockstep so aborted client streams never wedge the pipeline.
5. **Use `s/S` (`0/2` and `1/2`), not `start:end`:**
   Core `Engine::pipe_role()` only parses `s/S` (`0/2` and `1/2`). Range syntax `start:end` is accepted only for plugin unit tests and emits a `rad_note` warning. Multi-stage `S > 2` and `tp > 2` (`world > PipeRelay::kReaders = 2`) return `RAD_E_UNSUPPORTED`.
6. **Multimodal image/video support (matching `mm-max-patches` on both stages):**
   Stage 0 runs the real BF16 vision tower (with optional `vision-tower-placement: ram`). Stage 1 automatically registers a zero-weight, zero-compute passthrough encoder (`pipe_vision_passthrough`) when `mm-max-patches > 0` (the default), so both stages expand identical placeholder tokens, 3D mRoPE positions, and Gemma 4 bidirectional vision spans without desyncing `PipeRelay` or loading vision weights on Stage 1. Always use the same `mm-max-patches` value on both stages: omit it (or set identical positive values) for multimodal serving, or set `mm-max-patches: 0` on **both** Stage 0 and Stage 1 for text-only serving so both stages reject media with HTTP 501 (`not_implemented_error`) cleanly without desyncing `PipeRelay`. Never mix `mm-max-patches > 0` on Stage 0 with `mm-max-patches: 0` on Stage 1.
7. **High-concurrency VRAM sizing (`max-num-seqs: 32`):**
   With `batch split ON`, Stage 0 allocates two activation arenas. When serving `max-num-seqs: 32` on 32 GiB GPUs with large-KV models (Gemma 4 26B/31B, Ripple-65B), cap `max-model-len: 65536` so `vram_kv` leaves full headroom for weights, and ensure your dual-stage HTTP proxy uses a listen backlog `>= 128`.
8. **Matching stage schedules:**
   Both Stage 0 and Stage 1 configs MUST share identical `max-model-len`, `max-num-batched-tokens`, `max-num-seqs`, `kv-cache-dtype`, and fixed `num-speculative-tokens` (omit adaptive draft options such as `draft-window: adaptive` or asymmetric `ngram-placement: ram`).

## Verified 4x RDNA 4 (300 W) `TP4` vs. `PP2xTP2` Summary (`v2.7.0`, `batch split ON`)

| Model (Spec) | Mode | c=1 med | c=8 agg (TTFT p50) | c=32 agg (TTFT p50) | Prefill 16k | Prefill 32k | Prefill 64k |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 26B-A4B K4 (`DFlash1 15`) | `TP4` | `488.4` | `1037.2` (`130.0 ms`) | `1660.1` (`304.1 ms`) | `11952.8` | `11373.4` | `10248.8` |
| Gemma 4 26B-A4B K4 (`DFlash1 15`) | `PP2xTP2` | `349.9` | **`1090.4`** (`96.2 ms`) | **`1665.5`** (`205.5 ms`) | **`16426.5`** (`+37%`) | **`16077.1`** (`+41%`) | **`13874.0`** (`+35%`) |
| Gemma 4 31B Dense K4 (`MTP 6`) | `TP4` | `276.9` | `804.0` (`148.1 ms`) | `1203.4` (`431.6 ms`) | `4541.4` | `4222.4` | `3678.6` |
| Gemma 4 31B Dense K4 (`MTP 6`) | `PP2xTP2` | `165.6` | `651.8` (`110.1 ms`) | `1158.9` (`349.8 ms`) | **`5892.0`** (`+30%`) | **`5583.4`** (`+32%`) | **`4665.6`** (`+27%`) |
| Qwen4-35B-A3B m594 (`DFlash2 15`) | `TP4` | `293.1` | `612.0` (`111.7 ms`) | `972.4` (`247.9 ms`) | `10459.7` | `10387.1` | `10350.0` |
| Qwen4-35B-A3B m594 (`DFlash2 15`) | `PP2xTP2` | `205.1` | **`689.3`** (`73.8 ms`) | **`1042.3`** (`85.0 ms`) | **`19168.4`** (`+83%`) | **`20680.8`** (`+99%`) | **`21556.4`** (`+108%`) |
| Qwen4-35B-A3B m594 (`MTP 6` + coupling) | `TP4` | `370.4` | `965.0` (`60.4 ms`) | `1559.8` (`120.7 ms`) | `10459.8` | `10383.9` | `10335.0` |
| Qwen4-35B-A3B m594 (`MTP 6` + coupling) | `PP2xTP2` | `245.0` | `852.3` (`49.7 ms`) | `1488.8` (`65.8 ms`) | **`19017.2`** (`+82%`) | **`20455.7`** (`+97%`) | **`21246.0`** (`+106%`) |
| Ripple-65B m410 (`DFlash2 15`) | `TP4` | `148.5` | `191.2` (`376.2 ms`) | `209.3` (`1272.1 ms`) | `1815.7` | `1746.2` | `1624.0` |
| Ripple-65B m410 (`DFlash2 15`) | `PP2xTP2` | `95.4` | `168.9` (`158.0 ms`) | **`214.3`** (`484.5 ms`) | **`1868.5`** (`+3%`) | **`1939.3`** (`+11%`) | **`1883.3`** (`+16%`) |
| Ling-3.0-flash-Sante m350-a8 (`MTP 3` + coupling) | `TP4` | `233.1` | `744.8` (`70.4 ms`) | `N/A` | `7267.5` | `6444.6` | `5357.7` |
| Ling-3.0-flash-Sante m350-a8 (`MTP 3` + coupling) | `PP2xTP2` | `177.4` | `660.6` (`85.3 ms`) | `N/A` | **`9181.3`** (`+26%`) | **`7491.7`** (`+16%`) | `5163.7` (`-4%`) |
| LingSante-3.1-air-VL K4.0-v (`no-MTP`, Vision S0) | `TP4` | `121.0` | `526.1` (`59.1 ms`) | `N/A` | `7433.6` | `7227.1` | `6779.8` |
| LingSante-3.1-air-VL K4.0-v (`no-MTP`, Vision S0) | `PP2xTP2` | `102.8` | `494.6` (`66.2 ms`) | `N/A` | **`10686.6`** (`+44%`) | **`10946.2`** (`+52%`) | **`10312.8`** (`+52%`) |

## Environment Variables

See [docs/ENVIRONMENT.md](ENVIRONMENT.md#experimental-pipeline-parallelism-pp2xtp2-commonktq_archrad_pipe_relayh) for the full variable table:

- `RADIANCE_KTQ_PP2XTP2`: Required runtime opt-in gate; set to `1` alongside `RADIANCE_PIPE_STAGE`.
- `RADIANCE_PIPE_STAGE`: Set to `0/2` on Stage 0 and `1/2` on Stage 1 (unset disables PP).
- `RADIANCE_PIPE_SHM`: Shared memory mmap base path (default `/dev/shm/radiance-pipe`; core also opens `<RADIANCE_PIPE_SHM>.tok`).
- `RADIANCE_PIPE_RING`: Ring slot depth in `2..16` (default `4`).
- `RADIANCE_PIPE_SYNC`: Set to `1` to bypass pinned host staging and the helper thread and copy synchronously on the step stream.
- `RADIANCE_PIPE_DEBUG`: Set to `1` to print `PP pipe:` transfer timing telemetry to `stderr`.

## Quick Start (4x RDNA 4)

### Option A: Docker Compose (Recommended, One Command)

Stage 0 and Stage 1 mount the **same single model YAML**, share `/dev/shm` via `ipc: service:stage0`, start in healthchecked order (`stage0 -> stage1 -> proxy`), and expose one OpenAI-compatible API at `http://127.0.0.1:8000/v1` via [`tools/pp2_proxy.py`](../tools/pp2_proxy.py):

```bash
MODEL_CONFIG=qwen4-35b-a3b.yaml \
MODELS_DIR=/path/to/rad-models \
OOT_DIR=/path/to/radiance-ktq-plugins \
PP2_CORE_IMAGE=hugypufy/radiance:pp2xtp2-2.9.0 \
  docker compose -f examples/pp2xtp2/docker-compose.yml up
```

### Option B: Bare-Metal One-Command Launcher

[`examples/pp2xtp2/run_pp2xtp2.sh`](../examples/pp2xtp2/run_pp2xtp2.sh) takes the same single model YAML, starts Stage 0 (`127.0.0.1:8080`), waits for `/health`, starts Stage 1 (`127.0.0.1:8081`), and fronts both with `tools/pp2_proxy.py` (`127.0.0.1:8000`):

```bash
RADIANCE_HOME=/path/to/oot-plugins:/opt/radiance/share/radiance \
  bash examples/pp2xtp2/run_pp2xtp2.sh examples/pp2xtp2/qwen4-35b-a3b.yaml
```

See [`examples/pp2xtp2/README.md`](../examples/pp2xtp2/README.md) for all unified per-model PP2xTP2 configs.
