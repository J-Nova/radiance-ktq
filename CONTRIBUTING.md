# Contributing to `radiance-ktq`

## Development Workflow

All plugin work happens publicly on [`git.radiance.stilldeadco.de/ktquant/radiance-ktq`](https://git.radiance.stilldeadco.de/ktquant/radiance-ktq) through issues, milestones, topic branches, and pull requests.

### Claim an Issue First

1. Check if the issue already has an assignee or an open PR.
2. Assign yourself (maintainers) or post a short note such as `Picking this up` (external contributors) before starting work.
3. Open a Draft PR early using `.gitea/PULL_REQUEST_TEMPLATE.md`.
4. Unassign yourself or leave a note if you pause or drop the issue.

### Branches

- `main`: Always buildable and release-ready. Force-pushes and branch deletion are disabled.
- Topic branches from `main`:
  - `feat/<scope>-<topic>`: new plugin, architecture, or capability
  - `fix/<scope>-<topic>`: bug, schema, or packaging fix
  - `perf/<scope>-<topic>`: measured speed or memory optimization
  - `docs/<topic>`: documentation, examples, or templates
  - `r<radiance>/<topic>`: larger ABI ports or multi-commit feature tracks
  - `<maintainer>/<topic>`: personal maintainer tracks (do not edit or rebase unless asked)
- Delete merged topic branches on the remote after merge.

### Issues, Labels, and Milestones

- Track release work under Radiance-agnostic milestones (`r0.8.0`, `r0.9.0`, `r1.0.0`, `backlog`).
- Link active PRs with `Ref: #<N>`. Use `Closes #<N>` only after you verify and tick every acceptance checkbox on the issue.
- Attach at least one type label (`bug`, `feature`, `perf`, `docs`, `packaging`) and matching `area:*` labels to every issue and PR.
- Use `.gitea/ISSUE_TEMPLATE/` for new bug reports and feature requests.

### Pull Requests and Releases

- Submit changes against `main` using `.gitea/PULL_REQUEST_TEMPLATE.md`.
- Prefer **Rebase / Merge** with clean Conventional Commits so every contributor keeps commit authorship.
- **Tag format:** `ktq-<radiance>-r<MAJOR>.<MINOR>.<PATCH>`:
  - Feature and optimization releases bump `MINOR` (for example `ktq-2.13.0-r0.7.8`).
  - Bug-fix and ABI compatibility patches bump `PATCH` (for example `ktq-2.13.0-r0.7.9`).
  - Unchanged rebuilds for a patch Radiance release keep the same OOT SemVer.
- **Zero open issues gate:** Never cut a release while open issues remain on its milestone. Close verified issues or move deferred items before tagging.
- **Release credits:** List and link every contributor with a concrete summary in `CHANGELOG.md` and release notes, update `CONTRIBUTORS.md`, and link `CONTRIBUTORS.md` plus `Full Changelog`.

## Commit Messages (Conventional Commits)

```text
<type>(<scope>): <imperative summary, max 72 chars>

<Short body explaining why and how it was verified.>

<Optional footer: Fixes #1, BREAKING CHANGE: ...>
```

- **Types:** `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `chore`. Mark breaking changes with `!` after `<scope>` and a `BREAKING CHANGE:` footer.
- **Scopes:** `ktqi`, `ktqi_heph`, `ktquant`, `hyv4flash`, `libr4d_hy4flash`, `libr4d_bailing`, `ricursive_ktq`, `libr4d_ricursive`, `qwen4_ktq`, `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `qwen35_ktq`, `gemma4_ktq`, `libr4d_gemma4`, `bailing_ktq`, `nemotronh_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `deepseek41_ktq`, `libr4d_deepseek41`, `museglimmer_ktq`, `libr4d_museglimmer`, `nemochonk_ktq`, `libr4d_nemochonk`, `docker`, `tools`, `examples`, `docs`, `release`, `repo`.

## Required Verification Before Merging

1. Keep compatibility with unmodified stock Radiance `v2.13.0` (Plugin ABI 53) and zero core patches.
2. Keep every decode/verify GPU kernel ABI 53 chain-safe (`r4dchain` wrappers, `0` scalar loads after chain acquire) and pass `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check`. Verify `0` VGPR spills with `tools/spill_audit_oot.py`.
3. Pass `tools/verify_oot.sh` (full build, host tests, `rad-info --plugins`, `rad-schemas` with `0` disagreements, and isolated plugin builds). Use `--skip-isolated` for fast PR iteration, and run the full pass before tagging.
4. Pass `tools/smoke_docker_oot.sh` against unmodified `stilldeadcode/radiance:2.13.0` when changing packaging, Dockerfiles, or schemas.
5. Pass CPU CI checks (`.forgejo/workflows/ci.yml`: unit tests, syntax checks, dry-runs, `tools/validate_ci_configs.py`, and `tools/lint_repo.py --privacy`).
6. Include greedy parity, full-vocab KL, and A/B speed numbers for kernel or architecture hot-path changes. Run `tools/gpu_gate_oot.sh --suite quick|full` on RDNA 4 hardware.
7. Write clear English prose and plain ASCII Markdown.

Release helper commands (see [`docs/AUTOMATION.md`](docs/AUTOMATION.md)):
- `tools/release_oot.sh --version <tag> --prefix <sdk-prefix>` (or `--dry-run`)
- `python3 tools/bump_radiance_version.py --version <X.Y.Z> --abi <N>`
- `tools/auto_release_gate.sh` and `tools/check_release_ready.py`

## Quantization Tooling and Shared Artifacts

`radiance-ktq` holds C++/HIP engine plugins, recipes, and serving configs. Quantization tooling and large model artifacts live in two companion locations:

- **Tooling repository ([`ktquant/ktq-tooling`](https://git.radiance.stilldeadco.de/ktquant/ktq-tooling)):** calibration corpus builders (`calibration/`), Hessian/quantizer patches (`patches/`), local ladder runner (`ktq_ladder/`), QAT tooling (`ktq_qat/`), evaluation harness (`eval/`), and hygiene checks (`tools/check_hygiene.py`).
- **Shared artifact workspace (`ktq-shared/`):** frozen calibration tensors (`calibration/<model>/`), evaluation corpora and Radiance-native BF16 KLD references (`eval/`), and per-model basis ladders and sanitized reports (`models/<model>/`). Keep calibration datasets and evaluation benchmarks strictly separated.

## Plugin and Model Maturity Policy

Model families in `README.md` use four tiers (`Tier 1`, `Tier 2`, `Tier 3`, `Tier 4`). Legacy plugins, experimental engine features, and out-of-scope workloads stay outside the tiers.

### Tier 4

- Builds against unmodified stock Radiance `v2.13.0` (Plugin ABI 53).
- Passes `tools/verify_oot.sh` (including `0` schema disagreements and isolated builds) and `tools/smoke_docker_oot.sh`.
- Passes `tools/chain_scalar_audit_oot.py --check` (`0` violations) and `tools/spill_audit_oot.py` (`0` spills) for HIP plugins.
- Wired into `tools/package_release.sh`, docs, and `NOTICE`. Synthetic host test weights are allowed while a public checkpoint is in progress.

### Tier 3

- Meets all Tier 4 criteria.
- Ships a checked-in recipe under `plugins/ktquant/recipes/` passing `ktq_recipe_check.py` and `ktq_level_stamp.py`.
- Verified live on RDNA 4 against BF16 (greedy parity, full-vocab KL, top-1, `c1`/`c8` speed).
- Keeps all multimodal towers in BF16 and best available speculation (or documents upstream `CORE` limits), plus a serving config in `examples/`.

### Tier 2

- Meets all Tier 3 criteria.
- Actively maintained across Radiance updates with live RDNA 4 multi-card TP gates and prefill/decode regression tracking.

### Tier 1

- Meets all Tier 2 criteria and passes the full release gate on unmodified `stilldeadcode/radiance`:
  - Full-vocab KL and top-1 match the published model card.
  - Near-full-context needle test passes.
  - Thinking on/off, tool calls, system role, and media work cleanly.
  - Speculation on/off gives consistent answers.
  - Supported TP1/TP2/TP4 topologies verified up to `c=8` (plus power-of-two prefill ladders for kernel changes) with zero open P0/P1 regressions.

### Delta Kernel Shadowing and Upstream Policy

- **Tier 1 and Tier 2:** Shadowing stock `libr4d` ops in an OOT `libr4d_*` delta plugin is allowed when it delivers a verified speed or quality advantage. Submit general, non-KTQ RDNA 4 kernels upstream to [`radiance/radiance-ro`](https://git.radiance.stilldeadco.de/radiance/radiance-ro) in small PRs and drop the OOT override once upstream ships an equal or faster implementation.
- **Tier 3 and Tier 4:** Target zero custom HIP (`libr4d_*`) plugins. Keep architecture plugins thin over stock `libr4d` and `ktqi`, and push missing general RDNA 4 ops upstream.

### Outside the 4 Model Tiers

- **Legacy:** Buildable without active quantization or release gates (for example `qwen35moe`).
- **Experimental Engine Features:** Opt-in cross-model features (`PP2xTP2` on branch `exp/pp2xtp2`, protected BF16 outlier experts, `KTQI_MOE_H_A8=1`).
- **Out of Scope:** Small encoder-only BERT embedders and cross-encoder rerankers (use stock Radiance BF16/FP8; decoder-backbone retrieval via `nemotron35_embed_ktq` and `nemotron35_decision_ktq` sits in Tier 4).

### Entry, Promotion, and Demotion

- **Entry:** New models start at Tier 4 after passing all Tier 4 checks.
- **Promotion:** Promote via a gate PR recording measurements and verification logs.
- **Demotion:** Demote if an ABI break, P0/P1 regression, schema disagreement, or chain-audit failure invalidates the tier until fixed and re-verified.
