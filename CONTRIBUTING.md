# Contributing to `radiance-exl3-oot`

## Commit Messages (Conventional Commits)

Use Conventional Commits starting from `exl3-2.4.1-r4`:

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
5. Keep all docs, comments, and commit messages in plain ASCII and clear technical English.
