# Release Automation and CI Fast-Path Guide

This guide explains how `radiance-ktq` detects upstream `StillDeadcode/radiance` releases, classifies risk, runs CPU CI and ROCm gates, and stages Draft releases.

## 1. CPU CI Speedups (`.forgejo/workflows/ci.yml`)

- **Concurrency Cancellation:** A new push cancels older in-progress CI runs on the same PR or on `main`, preventing redundant queued runs during batch merges.
- **Fast PR Turnaround + Full `main` Matrix:** Pull requests run `checks` plus `host-build` (`clang`, all host CTests, and `rad-schemas` parity). Pushes to `main` and manual `workflow_dispatch` runs also execute `host-build-gcc-isolated` (`gcc`, all host CTests, and all 16 isolated per-plugin builds).
- **Fail-Safe Docs-Only Fast Path (`tools/ci_change_filter.py`):** If every changed file is pure documentation or license metadata (`*.md`, `LICENSE`, `NOTICE`, `LICENSES/**`, `.gitea/**`), CI skips `host-build` and `host-build-gcc-isolated`. The `checks` job still runs Python unit tests, YAML/recipe checks, `CHANGELOG.md` and `CONTRIBUTORS.md` checks, ABI target sync, and privacy/ASCII lint. Any code, CMake, script, config, recipe, workflow, or empty diff runs the C++ jobs.

## 2. Upstream Release Watcher (`upstream-watch.yml`)

`.forgejo/workflows/upstream-watch.yml` runs every 30 minutes via `tools/upstream_watch.py`:

1. Compares `StillDeadcode/radiance` tags and Docker Hub `stilldeadcode/radiance:<ver>` against `radiance-target.json`.
2. Diffs `v<current>..v<latest>` and assigns a deterministic risk level:
   - **`LOW`:** Unchanged `RAD_ABI_VERSION` and zero deltas in vendored headers, `abi/`, `arch/common/`, tracked reference archs, `libr4d/`, or config flags.
   - **`MEDIUM`:** ABI bump, new config flags, or `abi/` / `arch/common/` / tracked arch / `libr4d/` deltas with zero vendored header touches and zero removed ABI rows.
   - **`HIGH`:** Any vendored header in `radiance-target.json` touched (`rad_block_gemma4_unified.h`, `rad_block_ple.h`, `rad_qsa.h`, `radio.h`, `pixtral.h`, `ds41_vision.h`, `ds41_walk_geom.h`, `rad_deepseek41_chat.h`, `r4d_dflash_conv_body.h`), any removed `rad_abi_layout_rows.h` row, or unparseable `RAD_ABI_VERSION`.
3. Runs `tools/bump_radiance_version.py`, pushes `feat/radiance-<ver>-port`, and opens a tracking Issue and Draft PR to trigger CPU CI.

## 3. Parallel ROCm Release Gate (`tools/auto_release_gate.sh`)

Run on an RDNA 4 (`gfx1201`) build host after the port PR passes CPU CI:

```bash
bash tools/auto_release_gate.sh \
  --version ktq-<ver>-r<rev> \
  --lock-file /path/to/.build.lock \
  --radisa-dir /path/to/radisa \
  --radisa-jobs 16 \
  --radisa-cache-dir /path/to/radisa-elf-cache \
  --jobs 24
```

Pipeline stages:
1. **Unlocked:** Pull `stilldeadcode/radiance:<ver>` and extract `/opt/radiance` via `docker export | tar`.
2. **Scoped Build Lock:** Hold `--lock-file` only around `tools/verify_oot.sh` and `tools/package_release.sh`, then release it.
3. **Parallel Post-Checks:** Run `tools/smoke_docker_oot.sh --tarball`, `tools/release_notes_draft.py`, and optional parallel `radisa` binary ISA audit (`tools/radisa_audit_oot.py --strict`, unpacking embedded `gfx1201` ELF objects across `--radisa-jobs` workers with optional SHA-256 ELF caching; falls back to legacy `radisa/run.sh` when `radisa/check.py` is absent). Verifies `error == 0`, `incomplete == 0`, and `100%` decoded instructions.
4. Writes `GATE_REPORT_<ver>.md` and `GATE_REPORT_<ver>.json`.

## 4. Safe Draft-Only Release Staging

Verify all gates with `tools/check_release_ready.py`:

```bash
python3 tools/check_release_ready.py \
  --version ktq-<ver>-r<rev> \
  --milestone r<rev> \
  --tarball /path/to/radiance-ktq-ktq-<ver>-r<rev>-linux-x86_64-gfx1201.tar.gz \
  --gate-report /path/to/GATE_REPORT_ktq-<ver>-r<rev>.json \
  --require-radisa \
  --risk-level low
```

Stage a **Draft** release on Codeberg with `tools/create_draft_release.py`:

```bash
CODEBERG_TOKEN="$(cat /path/to/token)" python3 tools/create_draft_release.py \
  --version ktq-<ver>-r<rev> \
  --milestone r<rev> \
  --tarball /path/to/radiance-ktq-ktq-<ver>-r<rev>-linux-x86_64-gfx1201.tar.gz \
  --gate-report /path/to/GATE_REPORT_ktq-<ver>-r<rev>.json \
  --require-radisa \
  --risk-level low
```

Guardrails:
- Always creates `draft: true`, never pushes git tags, and never edits published releases.
- Blocks `MEDIUM` and `HIGH` risk updates unless `--allow-medium-risk` or `--allow-high-risk` is passed after review.
- Publishing the release and closing the milestone stay manual maintainer steps.
