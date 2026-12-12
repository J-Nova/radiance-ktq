# Contributing to `radiance-ktq`

## Development & Release Workflow

Starting from `exl3-2.4.1-r0.4.0`, all plugin development happens publicly on Codeberg through branches, issues, milestones, and pull requests.

### Check and Claim the Issue Before Starting

1. Before you start work on an issue, check whether it already has an assignee or an open Draft or Ready pull request.
2. Maintainers assign themselves to the issue immediately as the first step before creating a branch or editing code.
3. External contributors without assign permission post a short comment on the issue (for example, `Picking this up`) and open a Draft PR early once work starts.
4. If you pause or stop work on an issue, unassign yourself (or leave a short note on the issue) so others can pick it up.

### Branches

- `main`: Always buildable and release-ready. Force-pushes and branch deletion are disabled.
- Topic branches: Branch from `main` using a clear prefix:
  - `feat/<scope>-<topic>`: new plugin, architecture, or capability
  - `fix/<scope>-<topic>`: bug fix, schema fix, or packaging fix
  - `perf/<scope>-<topic>`: measured speed or memory optimization
  - `docs/<topic>`: documentation, examples, or templates
  - `r<radiance>/<topic>`: larger ABI-tied ports or multi-commit feature tracks (for example `r2.4.1/hy4-trunk-fusions`)
  - `<maintainer>/<topic>` (for example `hero/performance-optimizations-3`): personal multi-commit maintainer tracks. Other maintainers do not edit, rebase, or open PRs from personal track branches unless asked.
- Delete merged topic branches on the remote after merge to keep the branch list clean.

### Issues, Labels, and Milestones

- Track planned release work under Radiance-agnostic milestones (`r0.7.0`, `r0.9.0`, `r1.0.0`, `backlog`); the concrete Radiance version is bound at tag time.
- Maintainers (`Hero422`, `keptn42`) can self-service issues and milestones directly:
  1. Open a new issue (or pick any unassigned issue under `r0.7.0` / `backlog`) and assign yourself immediately before editing code.
  2. Link commits and PRs with `Ref: #<N>` while work is in progress; switch to `Closes #<N>` once every acceptance checkbox on the issue is verified and ticked.
  3. Open a Draft PR (`WIP: ...`) early for larger tracks so both sides can see active work and avoid duplicate effort.
- Use the Markdown issue templates in `.gitea/ISSUE_TEMPLATE/` for bug reports and feature requests.

### Pull Requests and Merge Policy

- Submit all non-trivial changes as pull requests against `main` using `.gitea/PULL_REQUEST_TEMPLATE.md`.
- Maintainers (`keptn42`, `Hero422`) can merge verified PRs directly without a second approval gate.
- Prefer **Rebase / Merge** with clean Conventional Commits so every external contributor keeps original commit authorship. Use squash only for messy WIP histories while preserving contributor attribution.

### Release Cadence and Tags

- `ktq-<radiance>-r<MAJOR>.<MINOR>.<PATCH>` (starting from `ktq-2.6.0-r0.6.0`; historical tags through `exl3-2.5.0-r0.5.1` remain intact):
  - Planned feature, model, and optimization releases bump `MINOR` (for example `exl3-2.4.1-r0.4.0`, `exl3-2.4.1-r0.5.0`, `ktq-2.6.0-r0.6.0`).
  - Targeted bug-fix patches and Radiance ABI / compatibility ports between feature milestones bump `PATCH` (for example `exl3-2.4.1-r0.4.1`, `exl3-2.5.0-r0.5.1`, `ktq-2.6.0-r0.6.1`) so planned `MINOR` milestones stay intact and tags stay strictly monotonic.
  - Only an unchanged source rebuild for a newer patch Radiance release keeps the same OOT SemVer (for example `ktq-2.6.1-r0.6.0`).
  - `r1.0.0` marks 1.0 stability of the OOT plugin suite.
- **Zero open issues on release milestone (hard gate):** Never cut or publish a release while open issues remain attached to its Codeberg milestone. Before tagging, every issue on the target milestone must either have all verified acceptance checkboxes ticked and be closed, or be explicitly moved to a later milestone (`r0.7.0`, `backlog`) with a short rationale comment. Close the milestone (`open_issues == 0`) as part of publishing the release.
- Every release lists and links all contributing authors in `CHANGELOG.md` and release notes based on git commit authorship and issue reports, writes a short concrete summary of each contributor's changes next to their handle (including maintainers), updates `CONTRIBUTORS.md`, and links both `CONTRIBUTORS.md` and the `Full Changelog` tag compare URL under `Contributors`.
- When upstream Radiance moves to a new ABI (for example `v2.6.0`), the previous line can keep an optional `release/<radiance>` maintenance branch while `main` tracks the new Radiance release.

## Commit Messages (Conventional Commits)

Use Conventional Commits starting from `exl3-2.4.1-r0.4.0`:

```text
<type>(<scope>): <imperative summary, max 72 chars>

<Short body explaining why the change is needed and how it was verified.>

<Optional footer: Fixes #1, BREAKING CHANGE: ...>
```

### Types
- `feat`: new plugin capability, architecture support, or CLI/config option
- `fix`: bug fix, schema alignment, or build/packaging fix
- `perf`: measured speed or memory optimization
- `refactor`: code cleanup without behavior change
- `test`: new or expanded unit, claim, smoke, or GPU tests
- `docs`: README, build docs, parity matrix, examples, or changelog
- `build`: CMake, Dockerfile, or install script updates
- `chore`: routine maintenance

Mark breaking or config-migration changes with `!` after the scope (for example, `feat(libr4d_hy4flash)!: require stock libr4d in Hy4 configs`) and include a `BREAKING CHANGE:` footer.

### Scopes
Use the plugin or top-level area name:
`ktqi`, `ktqquant`, `hyv4flash`, `libr4d_hy4flash`, `libr4d_bailing`, `ricursive_ktq`, `libr4d_ricursive`, `qwen4_ktq`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `qwen35_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `deepseek41_ktq`, `docker`, `tools`, `examples`, `docs`, `release`, `repo`.

## Required Verification Before Merging

1. Keep stock Radiance `v2.9.0` (Plugin ABI 50) compatibility with zero core patches.
2. Keep every decode/verify GPU kernel ABI 50 chain-safe (`r4dchain` wrappers, `0` scalar loads after chain acquire) and pass `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check`. Verify `0` VGPR spills separately from compiler or ELF metadata (not checked by `chain_scalar_audit_oot.py`).
3. Pass `tools/verify_oot.sh` (full build, host tests, `rad-info --plugins`, `rad-schemas` with `0` disagreements, and isolated plugin builds). For fast PR iteration with automatic `ccache`, run `tools/verify_oot.sh --skip-isolated <sdk-prefix> <build-root>` first and run the full pass (including isolated builds) before release tagging.
4. Pass `tools/smoke_docker_oot.sh` against unmodified `stilldeadcode/radiance:2.9.0` when changing packaging, Dockerfiles, or schemas.
5. Pass CPU CI checks (`.forgejo/workflows/ci.yml`: Python unit tests, script syntax, dry-runs, and `tools/validate_ci_configs.py`).
6. Include greedy parity, full-vocab KL, and short A/B speed numbers when changing kernels or architecture hot paths. Use `tools/gpu_gate_oot.sh --suite quick|full` on RDNA 4 hardware to run the GPU ctest suite, chaining/KDA checks, and emit structured JSON/Markdown gate reports (`--dry-run` works on CPU-only machines).
7. Clear technical English and plain Markdown are appreciated for docs, but never let formatting hold back a useful fix or PR. Maintainers can polish wording during review.

For release preparation, run `tools/release_oot.sh --version <tag> --prefix <sdk-prefix>` (or `--dry-run` on CPU) to orchestrate `verify_oot.sh`, `package_release.sh`, `smoke_docker_oot.sh --tarball`, and `release_notes_draft.py` before tagging or publishing.
To bump the target Radiance version and plugin ABI across the repository in one step, run `python3 tools/bump_radiance_version.py --version <X.Y.Z> --abi <N>` (verified in CI via `--check` against `radiance-target.json`).
Automated upstream release checks and ABI/header impact reports run via `.forgejo/workflows/upstream-watch.yml` (`tools/upstream_watch.py`), and `tools/auto_release_gate.sh` extracts `/opt/radiance` from `stilldeadcode/radiance:<ver>` and runs the full verification, packaging, Docker smoke, and optional `radisa` ISA audit pipeline without tagging or publishing.

## Plugin and Model Maturity Policy

Supported model families in `README.md` use a **4-tier model classification** (`Tier 1: First Citizen`, `Tier 2: Second Lane`, `Tier 3: Good Support`, and `Tier 4: WIP`).
Maintenance/Legacy plugins, experimental engine features, and out-of-scope workloads are tracked outside the 4 model tiers so model maturity stays clear.

### Tier 4: WIP (Incubator)

Entry criteria for a new or unfinished model line ("it works", on-demand support):

- Builds against unmodified stock Radiance `v2.9.0` (Plugin ABI 50) with zero core patches.
- Passes `tools/verify_oot.sh` (full build, host tests, `rad-info --plugins`, `rad-schemas` with `0` disagreements, and isolated per-plugin builds).
- Passes `tools/smoke_docker_oot.sh` on unmodified `stilldeadcode/radiance:2.9.0`.
- Passes `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check` with `0` scalar-load violations after chain acquire (for HIP kernel plugins). Verify `0` VGPR spills separately via `tools/spill_audit_oot.py` or ELF metadata.
- Included in `tools/package_release.sh`, plugin documentation, and `NOTICE`.
- Synthetic host test weights are acceptable while a public KTQ checkpoint is still in progress.

### Tier 3: Good Support

Promotion criteria from `Tier 4 (WIP)` to `Tier 3 (Good Support)` (solid support, no bespoke per-release kernel churn):

- Meets all `Tier 4 (WIP)` requirements.
- Includes a checked-in recipe under `plugins/ktqquant/recipes/` that passes `tools/ktq_recipe_check.py` and `mad` codebook stamp verification (`tools/ktq_level_stamp.py`).
- Verified with live RDNA 4 GPU runs against the BF16 reference (greedy parity, full-vocab KL divergence, and top-1 agreement) plus `c1` and `c8` speed numbers.
- Keeps all available multimodal towers in BF16 and keeps the best available speculation, or documents any stock Radiance `CORE` limit explicitly.
- Includes a verified serving configuration under `examples/`.

### Tier 2: Second Lane (Strong Support)

Promotion criteria for `Tier 2 (Second Lane)`:

- Meets all `Tier 3 (Good Support)` requirements.
- Actively maintained across Radiance updates with live RDNA 4 serving gates, multi-card TP testing, and prefill/decode regression tracking.

### Tier 1: First Citizen (Mainline / Flagship)

Promotion criteria for `Tier 1 (First Citizen)`:

- Meets all `Tier 2 (Second Lane)` requirements.
- Passes the full release gate on unmodified stock `stilldeadcode/radiance`:
  - Full-vocab KL divergence and top-1 agreement match the published model card.
  - Near-full-context needle retrieval check passes.
  - Thinking on and off, tool calls, system role, and media (where supported) work cleanly.
  - Draft speculation on and off produces consistent answers.
  - Supported TP1, TP2, and TP4 topologies are verified up to `c=8` (plus standardized power-of-two prefill ladders when kernel changes land).
  - Zero open P0 or P1 regressions.

### Outside the 4 Model Tiers

- **Maintenance / Legacy:** Older plugins kept buildable without active quantization or release-gate lanes (for example `qwen35moe`).
- **Experimental Engine Features:** Opt-in or incubating engine capabilities (`PP2xTP2`, protected BF16 outlier experts, `KTQI_MOE_H_A8=1`) that span multiple models.
- **Out of Scope:** Standalone embedding and cross-encoder reranker models (use stock Radiance BF16/FP8).

### Entry, Promotion, and Demotion

- **Entry:** New models enter at `Tier 4 (WIP)` after passing every `Tier 4` check.
- **Promotion:** A model moves to `Tier 3`, `Tier 2`, or `Tier 1` through a dedicated gate PR that records the required measurements and verification outputs.
- **Demotion:** A model moves down a tier if an upstream Radiance change, unfixed P0/P1 regression, schema disagreement, chain-audit failure, or broken serving path invalidates its current tier criteria until a fix re-verifies the gate.
