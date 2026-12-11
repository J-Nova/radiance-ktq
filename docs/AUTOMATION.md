# Release Automation and CI Fast-Path Guide

This document describes how `radiance-ktq` detects new upstream `StillDeadcode/radiance`
releases, classifies risk, runs fast CPU CI and ROCm verification gates, and stages
Draft-only releases for maintainer sign-off.

## 1. CPU CI Speedups (`.forgejo/workflows/ci.yml`)

- **PR Concurrency Cancellation:** Pushing a new commit to an open PR automatically
  cancels any older in-progress PR CI run for the same PR number. `push` runs on `main`
  never cancel in-progress runs.
- **Fail-Safe Docs-Only Fast Path (`tools/ci_change_filter.py`):** The `checks` job
  inspects the changed file list before `host-build` starts. If every changed file is
  pure documentation or license metadata (`*.md`, `LICENSE`, `NOTICE`, `LICENSES/**`,
  `.gitea/**`), `host-build` (GCC + Clang `HIP=OFF`, `rad-schemas`, and 12 isolated
  builds) is skipped while `checks` still validates unit tests, YAML/recipe syntax,
  `CHANGELOG.md`, `CONTRIBUTORS.md`, target ABI sync, and privacy/ASCII lint. Any
  code, CMake, script, config, recipe, workflow, or ambiguous/empty diff always runs
  the full C++ matrix.

## 2. Upstream Release Watcher and Risk Classification

`.forgejo/workflows/upstream-watch.yml` runs every 30 minutes (and on manual
`workflow_dispatch`) using `tools/upstream_watch.py`:

1. Queries `StillDeadcode/radiance` Git tags (plus Docker Hub `stilldeadcode/radiance:<ver>`)
   against `radiance-target.json`.
2. Diffs `v<current>..v<latest>` upstream and classifies risk deterministically:
   - **`LOW`:** Unchanged `RAD_ABI_VERSION`, zero vendored headers touched, zero `abi/`,
     `arch/common/`, tracked reference arch, `libr4d/`, or new config flag deltas.
   - **`MEDIUM`:** ABI bump, new config flags, or `abi/` / `arch/common/` / tracked
     arch / `libr4d/` deltas with zero vendored header touches and zero removed ABI rows.
   - **`HIGH`:** Any vendored header touched (`rad_block_gemma4_unified.h`,
     `rad_block_ple.h`, `rad_qsa.h`), any removed `rad_abi_layout_rows.h` row, or
     unparseable `RAD_ABI_VERSION`.
3. Runs `tools/bump_radiance_version.py`, pushes `feat/radiance-<ver>-port`, and opens a
   deduped tracking Issue and Draft PR to trigger CPU CI immediately.

## 3. Parallel ROCm Release Gate (`tools/auto_release_gate.sh`)

Run on an RDNA 4 (`gfx1201`) build host after the port PR passes CPU CI:

```bash
bash tools/auto_release_gate.sh \
  --version ktq-<ver>-r<rev> \
  --lock-file /path/to/.build.lock \
  --radisa-dir /path/to/radisa \
  --jobs 24
```

Pipeline stages:
1. **Unlocked:** Pull `stilldeadcode/radiance:<ver>` and extract `/opt/radiance` SDK via
   `docker export | tar`.
2. **Scoped Build Lock:** Hold `--lock-file` strictly around `tools/verify_oot.sh` and
   `tools/package_release.sh`, then release the lock immediately.
3. **Unlocked Parallel Post-Checks:** Run `tools/smoke_docker_oot.sh --tarball`,
   `tools/release_notes_draft.py`, and optional `radisa/run.sh` in parallel. `radisa` is
   validated from `coverage.json` (`100%` kernels and bytes decoded, `error == 0`,
   `incomplete == 0`).
4. Writes both `GATE_REPORT_<ver>.md` and machine-readable `GATE_REPORT_<ver>.json`.

## 4. Safe Draft-Only Release Staging

Before tagging or publishing, verify every release gate with `tools/check_release_ready.py`:

```bash
python3 tools/check_release_ready.py \
  --version ktq-<ver>-r<rev> \
  --milestone r<rev> \
  --tarball /path/to/radiance-ktq-ktq-<ver>-r<rev>-linux-x86_64-gfx1201.tar.gz \
  --gate-report /path/to/GATE_REPORT_ktq-<ver>-r<rev>.json \
  --require-radisa \
  --risk-level low
```

Once ready, stage a **Draft** release on Codeberg with uploaded `.tar.gz` and `.sha256`
assets using `tools/create_draft_release.py`:

```bash
CODEBERG_TOKEN="$(cat /path/to/token)" python3 tools/create_draft_release.py \
  --version ktq-<ver>-r<rev> \
  --milestone r<rev> \
  --tarball /path/to/radiance-ktq-ktq-<ver>-r<rev>-linux-x86_64-gfx1201.tar.gz \
  --gate-report /path/to/GATE_REPORT_ktq-<ver>-r<rev>.json \
  --require-radisa \
  --risk-level low
```

Safety guardrails:
- `tools/create_draft_release.py` always sets `draft: true`, never pushes git tags, and
  refuses to modify an already-published release.
- `MEDIUM` and `HIGH` risk updates are blocked by default until a maintainer explicitly
  opts in after reviewing the diff (`--allow-medium-risk` / `--allow-high-risk`).
- Publishing the live release and closing the milestone remain an explicit maintainer step.
