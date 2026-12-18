#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""ci_change_filter.py -- fail-safe docs-only change detector for Forgejo CPU CI.

Decides whether a commit range touches only non-build documentation/license files
(so heavy GCC/Clang C++ host builds can be skipped) or touches any build, code,
config, recipe, script, or workflow file (requiring full C++ host builds).

Fail-safe rule: any missing ref, empty diff, all-zero SHA, or git error ALWAYS
returns needs_cpp=true.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ZERO_SHA = "0" * 40
DOCS_ONLY_EXACT = {"LICENSE", "NOTICE"}
DOCS_ONLY_PREFIXES = ("LICENSES/", ".gitea/")


def is_docs_only_path(path: str) -> bool:
    norm = path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or ".." in norm.split("/"):
        return False
    if norm in DOCS_ONLY_EXACT:
        return True
    if any(norm.startswith(pfx) for pfx in DOCS_ONLY_PREFIXES):
        return True
    if norm.endswith(".md"):
        return True
    return False


def classify_changed_files(paths: list[str]) -> dict:
    cleaned = [p.strip() for p in paths if p and p.strip()]
    if not cleaned:
        return {
            "needs_cpp": True,
            "docs_only": False,
            "changed_count": 0,
            "cpp_trigger_files": [],
            "reason": "empty_diff_failsafe",
        }
    triggers = [p for p in cleaned if not is_docs_only_path(p)]
    docs_only = len(triggers) == 0
    return {
        "needs_cpp": not docs_only,
        "docs_only": docs_only,
        "changed_count": len(cleaned),
        "cpp_trigger_files": triggers,
        "reason": "docs_only" if docs_only else "code_or_config_changed",
    }


def git_changed_files(
    repo: Path,
    base_ref: str,
    head_ref: str,
    *,
    three_dot: bool = False,
) -> tuple[list[str] | None, str]:
    base = (base_ref or "").strip()
    head = (head_ref or "HEAD").strip()
    if not base or base == ZERO_SHA:
        return None, "missing_or_zero_base_ref"
    sep = "..." if three_dot else ".."
    res = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", f"{base}{sep}{head}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None, f"git_diff_failed_rc_{res.returncode}"
    files = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return files, "ok"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Classify changed files for CPU CI docs-only fast path.")
    ap.add_argument("--repo", default=".", help="Git repository path")
    ap.add_argument("--base", default="", help="Base git ref or commit SHA")
    ap.add_argument("--head", default="HEAD", help="Head git ref or commit SHA")
    ap.add_argument("--three-dot", action="store_true", help="Use git diff base...head (merge-base for PRs)")
    ap.add_argument("--github-output", default="", help="Optional GITHUB_OUTPUT file to append outputs")
    ap.add_argument("--json", action="store_true", help="Print JSON summary")
    args = ap.parse_args(argv[1:])

    files, status = git_changed_files(
        Path(args.repo).resolve(),
        args.base,
        args.head,
        three_dot=args.three_dot,
    )
    if files is None:
        result = {
            "needs_cpp": True,
            "docs_only": False,
            "changed_count": 0,
            "cpp_trigger_files": [],
            "reason": status,
        }
    else:
        result = classify_changed_files(files)

    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write(f"needs_cpp={'true' if result['needs_cpp'] else 'false'}\n")
            fh.write(f"docs_only={'true' if result['docs_only'] else 'false'}\n")
            fh.write(f"reason={result['reason']}\n")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        mode = "FULL_CPP_BUILD" if result["needs_cpp"] else "DOCS_ONLY_FAST_PATH"
        print(
            f"CI CHANGE FILTER: {mode} (changed={result['changed_count']}, "
            f"triggers={len(result['cpp_trigger_files'])}, reason={result['reason']})"
        )
        for f in result["cpp_trigger_files"][:10]:
            print(f"  trigger: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
