## Summary

- What changed and why (1 to 3 short sentences).

## Changes

- `scope`: concise description of each change.

## Verification

- [ ] `tools/verify_oot.sh` (full build, host tests, `rad-info --plugins`, `rad-schemas` 0 disagree, isolated builds)
- [ ] `tools/chain_scalar_audit_oot.py <build-dir> <out-dir> --check` and `tools/spill_audit_oot.py --check --check-scratch --check-waterfall <plugin.so>`
- [ ] `tools/smoke_docker_oot.sh` against `stilldeadcode/radiance:2.14.0` (if packaging, Docker, or schemas changed)
- [ ] GPU selftests / A/B numbers (if kernel or hot-path code changed)

## Breaking or Config Changes

- None (or describe required YAML/CLI updates).
