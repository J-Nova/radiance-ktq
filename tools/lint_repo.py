#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42
"""Optional maintainer linter for Markdown-only docs, STE01 plain-ASCII hygiene, and scripts.

Zero external dependencies. Intended as a local maintainer check before releases
rather than a hard CI gate on external pull requests.
"""

from __future__ import annotations

import glob
import os
import py_compile
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HTML_TAG_RE = re.compile(
    r"<(?:!DOCTYPE|!--|/?(?:a|b|br|code|details|div|em|h[1-6]|hr|i|img|li|ol|p|pre|span|strong|summary|table|tbody|td|th|thead|tr|ul))\b",
    re.IGNORECASE,
)
MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


def collect(patterns: list[str]) -> list[str]:
    found: set[str] = set()
    for pat in patterns:
        for p in glob.glob(os.path.join(ROOT, pat), recursive=True):
            if os.path.isfile(p):
                found.add(os.path.abspath(p))
    return sorted(found)


def check_ascii_and_eol(path: str, errors: list[str]) -> None:
    raw = open(path, "rb").read()
    if b"\r\n" in raw:
        errors.append(f"{rel(path)}: CRLF line endings found (use LF)")
    if raw and not raw.endswith(b"\n"):
        errors.append(f"{rel(path)}: missing trailing newline")
    for lineno, line in enumerate(raw.splitlines(), 1):
        bad = [b for b in line if b > 127]
        if bad:
            errors.append(
                f"{rel(path)}:{lineno}: non-ASCII byte(s) {bad[:4]} "
                "(use plain ASCII punctuation only; no em/en dashes, middle dots, or Unicode bullets)"
            )


def check_markdown(path: str, errors: list[str]) -> None:
    text = open(path, "r", encoding="utf-8", errors="replace").read()
    lines = text.splitlines()
    in_fence = False
    fence_start = 0
    in_frontmatter = False

    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if lineno == 1 and stripped == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if stripped.startswith("```"):
            if not in_fence:
                in_fence = True
                fence_start = lineno
            else:
                in_fence = False
            continue
        if in_fence:
            continue
        if line.endswith(" ") or line.endswith("\t"):
            errors.append(f"{rel(path)}:{lineno}: trailing whitespace")
        if HTML_TAG_RE.search(line):
            errors.append(f"{rel(path)}:{lineno}: raw HTML tag found (Markdown-only policy)")
        for match in MD_LINK_RE.finditer(line):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            resolved = os.path.normpath(os.path.join(os.path.dirname(path), target))
            if not os.path.exists(resolved):
                errors.append(f"{rel(path)}:{lineno}: broken local link '{target}'")

    if in_fence:
        errors.append(f"{rel(path)}:{fence_start}: unclosed fenced code block")


def check_scripts(errors: list[str]) -> None:
    sh_files = collect(["install.sh", "tools/*.sh"])
    for p in sh_files:
        res = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
        if res.returncode != 0:
            errors.append(f"{rel(p)}: bash syntax error: {res.stderr.strip()}")

    py_files = collect(["tools/*.py", "tools/tests/*.py"])
    for p in py_files:
        try:
            py_compile.compile(p, doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel(p)}: python syntax error: {exc}")


def main() -> int:
    errors: list[str] = []

    md_files = collect([
        "README.md",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "docs/**/*.md",
        "examples/**/*.md",
        "plugins/**/*.md",
        ".gitea/**/*.md",
    ])
    ascii_files = sorted(
        set(md_files)
        | set(collect([
            "NOTICE",
            "examples/*.yaml",
            "examples/*.yml",
            ".gitea/**/*.yml",
            ".forgejo/workflows/*.yml",
            "install.sh",
            "tools/*.sh",
            "tools/*.py",
            "tools/tests/*.py",
        ]))
    )

    for p in ascii_files:
        check_ascii_and_eol(p, errors)
    for p in md_files:
        check_markdown(p, errors)
    check_scripts(errors)

    if errors:
        for err in errors:
            print(f"LINT ERROR: {err}", file=sys.stderr)
        print(f"FAILED: {len(errors)} lint error(s).", file=sys.stderr)
        return 1

    print(f"LINT OK: {len(md_files)} Markdown file(s), {len(ascii_files)} ASCII/hygiene file(s) clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
