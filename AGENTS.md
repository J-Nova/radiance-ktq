# AGENTS.md: `radiance-ktq`

Out-of-tree KTQ (Knapsack Trellis Quant) kernel, importer, and model plugins for stock Radiance `v2.13.0` (Plugin ABI 53) on AMD RDNA 4 (`gfx1201`).

## Build, Lint, Test, and Audit Commands

Run CPU checks before opening any PR:

```bash
python3 tools/lint_repo.py --privacy
python3 tools/validate_ci_configs.py
python3 -B -m unittest discover -s tools/tests
python3 tools/bump_radiance_version.py --check
```

Configure and test against an installed Radiance ABI 53 SDK (`RADIANCE_SDK`):

```bash
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RADIANCE_SDK" -DKTQ_BUILD_HIP=OFF
cmake --build build-host -j"$(nproc)"
ctest --test-dir build-host -LE gpu --output-on-failure
```

For C++/HIP kernel changes, run GPU tests and RDNA 4 ISA/coherence audits against `build-hip`:

```bash
ctest --test-dir build-hip -L gpu --output-on-failure
python3 tools/spill_audit_oot.py build-hip/radiance_home --check --check-scratch --check-waterfall
python3 tools/chain_scalar_audit_oot.py build-hip /tmp/chain-asm --check
python3 tools/radisa_audit_oot.py build-hip/radiance_home --target gfx1201 --strict
```

## Repository Map

- `plugins/`: Kernel plugins (`ktqi`, `ktqi_heph`, `libr4d_*` delta kernels), `ktquant` importer/recipes, and `*_ktq` architecture plugins.
- `common/`: Shared `ktqimport` codecs (`ktq_hpack`, `ktq_eblock`), `ktq_arch` block helpers, `r4d_chain.h`, and common tests.
- `tools/`: Lint, CI config/recipe validators, ABI sync (`bump_radiance_version.py`), ISA/chain/spill audits, and release scripts.
- `docs/`: Canonical docs (`BUILD.md`, `ENVIRONMENT.md`, `AUTOMATION.md`, `FEATURE_PARITY.md`, `GLOSSARY.md`).
- `examples/`: Validated Radiance serving YAML configs and Docker Compose examples.
- `radiance-target.json`: Single source of truth for Radiance version (`2.13.0`), ABI (`53`), image tag, and vendored upstream headers.

## Boundaries

### Always

- Work on a dedicated topic branch or worktree from `main`; never commit directly to `main`.
- Follow STE01 (active voice, short sentences, plain verbs) and pure ASCII only (no em/en dashes, middle dots, or Unicode bullets).
- Preserve `LICENSE`, `NOTICE`, `SPDX-License-Identifier`, and `SPDX-FileCopyrightText` headers on every file, and attribute upstream authors accurately.
- Use Conventional Commits (`<type>(<scope>): <subject>`); see `CONTRIBUTING.md` for valid scopes and release rules.
- Implement ABI 53 kernel chaining (`rad_kernel_chain` / `r4dchain` wrappers via `r4d_chain.h`) on decode and verify GPU kernels.
- Keep legacy `exl3` dual-read compatibility intact until milestone `r0.9.0` (Issue #71).
- Label every new issue and PR immediately (`bug`/`feature`/`perf`/`docs`/`packaging` plus `area:*`), and tick all verified issue checkboxes before merging with `Closes #<N>`.
- Check `radiance-target.json` and `docs/BUILD.md` when adding or updating plugins so schema probes, `CMakeLists.txt`, and `validate_ci_configs.py` stay in sync.

### Ask First

- Changing `radiance-target.json` or updating vendored upstream headers.
- Changing public release tag conventions or tarball layout (`tools/package_release.sh`).
- Modifying `README.md` branding, messaging, or model maturity tier tables.
- Deleting or renaming files under `examples/*.yaml` (external Hugging Face model cards link to them).

### Never

- Edit or push directly to `main`, or touch, rebase, or open PRs on `hero/*` branches.
- Commit secrets, API tokens, internal hostnames, local IP addresses, or private filesystem paths.
- Remove or alter existing `SPDX-*`, copyright, or `NOTICE` attribution lines.
- Add AI/LLM credits, tool names, or "generated with" trailers to commits, PRs, code comments, or user-facing docs.
- Reformat or edit vendored upstream headers listed in `radiance-target.json` for style churn.
