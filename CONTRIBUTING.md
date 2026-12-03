# Contributing to `radiance-exl3-oot`

## Development & Release Workflow

Starting from `exl3-2.4.1-r0.4.0`, all plugin development happens publicly on Codeberg through branches, issues, milestones, and pull requests.

### Branches

- `main`: Always buildable and release-ready. Force-pushes and branch deletion are disabled.
- Topic branches: Branch from `main` using a clear prefix:
  - `feat/<scope>-<topic>`: new plugin, architecture, or capability
  - `fix/<scope>-<topic>`: bug fix, schema fix, or packaging fix
  - `perf/<scope>-<topic>`: measured speed or memory optimization
  - `docs/<topic>`: documentation, examples, or templates
  - `r<radiance>/<topic>`: larger ABI-tied ports or multi-commit feature tracks (for example `r2.4.1/hy4-trunk-fusions`)
- Delete merged topic branches on the remote after merge to keep the branch list clean.

### Issues, Labels, and Milestones

- Track planned release work under milestones (`exl3-2.4.1-r0.4.0`, `backlog`).
- Open a Draft PR early for larger changes so contributors can see active work and avoid duplicate effort.
- Use the Markdown issue templates in `.gitea/ISSUE_TEMPLATE/` for bug reports and feature requests.

### Pull Requests and Merge Policy

- Submit all non-trivial changes as pull requests against `main` using `.gitea/PULL_REQUEST_TEMPLATE.md`.
- Maintainers (`keptn42`, `Hero422`) can merge verified PRs directly without a second approval gate.
- Prefer **Rebase / Merge** with clean Conventional Commits so every external contributor keeps original commit authorship. Use squash only for messy WIP histories while preserving contributor attribution.

### Release Cadence and Tags

- `exl3-<radiance>-r<MAJOR>.<MINOR>.<PATCH>` (starting from `exl3-2.4.1-r0.4.0`):
  - Planned feature, model, and optimization releases bump `MINOR` (for example `exl3-2.4.1-r0.4.0`, `exl3-2.4.1-r0.5.0`).
  - Targeted bug-fix or regression patches bump `PATCH` (for example `exl3-2.4.1-r0.4.1`).
  - The same OOT feature set rebuilt for a newer Radiance release keeps its OOT SemVer (for example `exl3-2.4.2-r0.4.1`).
  - `r1.0.0` marks 1.0 stability of the OOT plugin suite.
- Every release lists and links all contributing authors in `CHANGELOG.md` and release notes based on git commit authorship.
- When upstream Radiance moves to a new ABI (for example `v2.5.0`), the previous line can keep an optional `release/<radiance>` maintenance branch while `main` tracks the new Radiance release.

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
`exl3i`, `exl3quant`, `hyv4flash`, `libr4d_hy4flash`, `ricursive_exl3`, `libr4d_ricursive`, `qwen35_exl3`, `gemma4_exl3`, `bailing_exl3`, `nemotronh_exl3`, `docker`, `tools`, `examples`, `docs`, `release`, `repo`.

## Required Verification Before Merging

1. Keep stock Radiance `v2.4.1` (Plugin ABI 46) compatibility with zero core patches.
2. Keep every decode/verify GPU kernel ABI 46 chain-safe (`r4dchain` wrappers, `0` scalar loads behind acquire, `0` VGPR spills) and pass `tools/chain_scalar_audit_oot.py --check`.
3. Pass `tools/verify_oot.sh` (full build, host tests, `rad-info --plugins`, `rad-schemas` with `0` disagreements, and isolated plugin builds).
4. Pass `tools/smoke_docker_oot.sh` against unmodified `stilldeadcode/radiance:2.4.1` when changing packaging, Dockerfiles, or schemas.
5. Include greedy parity, full-vocab KL, and short A/B speed numbers when changing kernels or architecture hot paths.
6. Clear technical English and plain Markdown are appreciated for docs, but never let formatting hold back a useful fix or PR. Maintainers can polish wording during review.
