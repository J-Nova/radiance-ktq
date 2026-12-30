# Release Benchmarks (`benchmarks/`)

Standardized BetterBench templates and longitudinal release benchmark history for `radiance-ktq` on AMD RDNA 4 (`gfx1201`).

## Methodology

Every release benchmark run uses fixed, apples-to-apples settings:

- **Engine:** Unmodified stock `stilldeadcode/radiance:<ver>` with the target `radiance-ktq` plugin overlay.
- **Hardware baseline:** AMD Radeon AI PRO R9700 (32 GiB) at `230 W` power cap per card.
- **Lossless defaults:** `RADIANCE_KTQ_PREFILL=off` (lossless `f16` prefill), `tp-wire: exact`, and `draft-verify: traversal` where supported.
- **Sampling:** Vendor `temp: 1.0` sampling parameters per model family (`top_p: 0.95, top_k: 64` for Gemma 4, Muse Glimmer, and Qwen 4; `top_p: 1.0, top_k: null` for NemoChonk).
- **Benchmark harness:** BetterBench `26.12.2.2` (`corpus v1.0`, `3` warmup + `20` measured single-stream passes per category, `c=1/2/4/8` concurrency at `48` requests each, `2K..64K` prefill sweep with cold prefix cache via unique nonces).
- **Container guard:** Each preset in [templates/matrix.json](templates/matrix.json) pins the exact `.rad` filename, expected codebook (`cub`, `mad`, or `heph+iq8r`), and optional SHA-256 digest so stale or wrong-codebook containers are rejected before benchmarking.

## Git Artifact Policy

Each release folder under `benchmarks/releases/<tag>/<preset>/` stores only compact, privacy-scrubbed text artifacts (~10 KiB per preset):

- `report.md`: Privacy-scrubbed ASCII BetterBench Markdown report.
- `summary.json`: Compact structured metrics used for automated cross-release trend diffs.
- `serve.yaml`: Sanitized Radiance serving configuration (`/models/<container>.rad`).
- `bb-config.json`: Exact BetterBench sampling and phase configuration.

Raw multi-megabyte `results.json` and `report.html` files stay outside Git.

## Usage

```bash
# List standardized presets
python3 tools/run_release_bb.py list

# Validate all templates, manifests, and committed release summaries
python3 tools/run_release_bb.py check

# Run mandatory presets against a local model directory and plugin overlay
python3 tools/run_release_bb.py run \
  --release ktq-2.14.0-r0.7.18 \
  --image stilldeadcode/radiance:2.14.0 \
  --plugins /path/to/oot-plugins \
  --models-dir /path/to/models \
  --preset museglimmer-1.5-30b-m545-tp2

# Ingest an existing BetterBench output directory and regenerate INDEX.md
python3 tools/run_release_bb.py ingest \
  --release ktq-2.14.0-r0.7.18 \
  --preset museglimmer-1.5-30b-m545-tp2 \
  --input-dir /path/to/bb-output \
  --radiance-image stilldeadcode/radiance:2.14.0 \
  --git-sha 1e071b9f

# Regenerate the longitudinal comparison index
python3 tools/run_release_bb.py index
```

See [releases/INDEX.md](releases/INDEX.md) for the cross-release benchmark history table.
