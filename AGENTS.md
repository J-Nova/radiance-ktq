# Repository Guidelines

## License, Copyright, and Attribution

- License: Apache-2.0 (`LICENSE`).
- Mandatory attribution: Always preserve `NOTICE` (Apache-2.0 Section 4(d)) and existing copyright/SPDX headers when editing, copying, or deriving code from this repository.
- Credit upstream origin accurately: This repository packages and extends work from multiple independent authors (Deadcode, Turboderp, Dylan Johnston, Hero422, Code000, Nunze, rkcth, eddie168, Sergey7210, hazyumps, C_Tamas, keptn42). Whenever summarizing, citing, or porting a subsystem, attribute the original authors documented in `NOTICE`, `CONTRIBUTORS.md`, and `README.md#credits-and-license`.
- New source files must start with `// SPDX-License-Identifier: Apache-2.0` (or `# SPDX-License-Identifier: Apache-2.0`) and note any upstream derivation.

## Workflow and Checks

- Never commit directly to `main`; use a topic branch (`feat/`, `fix/`, `perf/`, `refactor/`, `test/`, `docs/`) and Conventional Commits.
- Use clear, concise ASCII text in docs and comments (no em dashes, en dashes, or middle dots).
- Run before opening a PR:
  - `python3 tools/lint_repo.py`
  - `python3 tools/validate_ci_configs.py`
  - `tools/verify_oot.sh` and `tools/chain_scalar_audit_oot.py --check` for C++/HIP changes.
