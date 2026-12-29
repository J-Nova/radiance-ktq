#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Lint Markdown docs, heading anchors, source ASCII hygiene, SPDX headers, and scripts.

Uses Python standard library only. Collects tracked files with git ls-files
and falls back to glob matching when git metadata is absent. Supports optional
--privacy and --legacy-names scans.
"""

from __future__ import annotations

import argparse
import glob
import os
import py_compile
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HTML_TAG_RE = re.compile(
    r"<(?:!DOCTYPE|!--|/?(?:a|b|br|code|details|div|em|h[1-6]|hr|i|img|li|ol|p|pre|span|strong|summary|table|tbody|td|th|thead|tr|ul))\b",
    re.IGNORECASE,
)
MD_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
MD_REF_DEF_RE = re.compile(r"^\s*\[([^\]]+)\]:\s*(\S+)")
MD_REF_USE_RE = re.compile(r"!?\[([^\]]+)\]\[([^\]]*)\]")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

ASCII_ALLOWLIST = frozenset({
    "plugins/hyv4flash_ktq/chat.h",
})

SOURCE_ASCII_EXTS = frozenset({
    ".c", ".cc", ".cpp", ".go", ".h", ".hpp", ".hip", ".in", ".inc",
    ".cmake", ".md", ".mod", ".py", ".recipe", ".sh", ".txt", ".yaml", ".yml",
})
SOURCE_ASCII_NAMES = frozenset({
    "CMakeLists.txt", "Dockerfile", "LICENSE", "NOTICE",
})

SPDX_CODE_EXTS = frozenset({
    ".c", ".cc", ".cpp", ".go", ".h", ".hpp", ".hip", ".in", ".inc", ".py", ".sh", ".cmake",
})
SPDX_CODE_NAMES = frozenset({
    "CMakeLists.txt", "Dockerfile",
})
SPDX_LICENSE_RE = re.compile(
    r"SPDX-License-Identifier:\s*(?:Apache-2\.0|MIT)(?:\s+(?:AND|OR)\s+(?:Apache-2\.0|MIT))*\s*(?:\*/)?$",
    re.MULTILINE,
)
SPDX_COPYRIGHT_RE = re.compile(
    r"SPDX-FileCopyrightText:\s*Copyright\s+[0-9]{4}(?:-[0-9]{4})?\s+[A-Za-z0-9][^\r\n]*$",
    re.MULTILINE,
)

PRIVACY_PATTERNS = (
    (re.compile(r"\bvm125\b", re.IGNORECASE), "internal host name"),
    (re.compile(r"\bforge-compute-\d+\b", re.IGNORECASE), "internal host name"),
    (re.compile(r"\bforge-pi\b", re.IGNORECASE), "internal host name"),
    (re.compile(r"/mnt/(?:archiv|newmodels)/"), "local mount path"),
    (re.compile(r"/var/persistent/"), "local workspace path"),
    (re.compile(r"https?://[^\s)]*ktq-tooling\b", re.IGNORECASE), "private tooling repo URL"),
)

LEGACY_NAME_RE = re.compile(r"\b(exl3i|exl3quant|radiance-exl3-oot)\b")
LEGACY_ALLOW_PREFIXES = (
    "CHANGELOG.md",
    "CONTRIBUTORS.md",
    "NOTICE",
    "docs/",
    "common/ktqimport/",
    "common/ktq_arch/",
    "common/tests/",
    "plugins/ktqi/README.md",
    "plugins/ktqi/tests/",
    "plugins/ktquant/",
    "tools/tests/",
    "tools/ktq_recipe_check.py",
    "tools/validate_ci_configs.py",
    "tools/lint_repo.py",
)


def rel(path: str, root: str = ROOT) -> str:
    return os.path.relpath(path, root).replace(os.sep, "/")


def git_tracked_files(root: str = ROOT) -> list[str] | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", root, "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        files = [os.path.join(root, line) for line in out.splitlines() if line.strip()]
        return sorted(p for p in files if os.path.isfile(p))
    except (OSError, subprocess.CalledProcessError):
        return None


def collect(patterns: list[str], root: str = ROOT) -> list[str]:
    found: set[str] = set()
    for pat in patterns:
        for p in glob.glob(os.path.join(root, pat), recursive=True):
            if os.path.isfile(p):
                found.add(os.path.abspath(p))
    return sorted(found)


def github_heading_slug(text: str) -> str:
    """Compute GitHub/Forgejo-compatible heading anchor slug."""
    s = re.sub(r"`([^`]*)`", r"\1", text)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s", "-", s)
    return s


def extract_markdown_anchors(path: str) -> set[str]:
    anchors: set[str] = set()
    seen: dict[str, int] = {}
    in_fence = False
    with open(path, "r", encoding="utf-8", errors="replace") as fp:
        text = fp.read()
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = MD_HEADING_RE.match(line)
        if not m:
            continue
        base = github_heading_slug(m.group(2))
        if not base:
            continue
        cnt = seen.get(base, 0)
        seen[base] = cnt + 1
        anchors.add(base if cnt == 0 else f"{base}-{cnt}")
    return anchors


def check_ascii_and_eol(path: str, errors: list[str], root: str = ROOT) -> None:
    if rel(path, root) in ASCII_ALLOWLIST:
        return
    with open(path, "rb") as fp:
        raw = fp.read()
    if b"\r\n" in raw:
        errors.append(f"{rel(path, root)}: CRLF line endings found (use LF)")
    if raw and not raw.endswith(b"\n"):
        errors.append(f"{rel(path, root)}: missing trailing newline")
    for lineno, line in enumerate(raw.splitlines(), 1):
        bad = [b for b in line if b > 127]
        if bad:
            errors.append(
                f"{rel(path, root)}:{lineno}: non-ASCII byte(s) {bad[:4]} "
                "(use plain ASCII punctuation only; no em/en dashes, middle dots, or Unicode bullets)"
            )


def _validate_md_target(
    src_path: str,
    lineno: int,
    raw_target: str,
    anchor_cache: dict[str, set[str]],
    errors: list[str],
    root: str,
) -> None:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    # Strip optional title after whitespace: (path "title")
    target = target.split()[0] if target else ""
    if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
        return

    if "#" in target:
        file_part, frag = target.split("#", 1)
    else:
        file_part, frag = target, ""

    if file_part:
        resolved = os.path.normpath(os.path.join(os.path.dirname(src_path), file_part))
        if not os.path.exists(resolved):
            errors.append(f"{rel(src_path, root)}:{lineno}: broken local link '{raw_target}'")
            return
    else:
        resolved = src_path

    if frag and os.path.isfile(resolved) and resolved.endswith(".md"):
        if resolved not in anchor_cache:
            anchor_cache[resolved] = extract_markdown_anchors(resolved)
        if frag.lower() not in anchor_cache[resolved]:
            errors.append(
                f"{rel(src_path, root)}:{lineno}: broken Markdown heading anchor '#{frag}' in '{rel(resolved, root)}'"
            )


def check_markdown(
    path: str,
    errors: list[str],
    anchor_cache: dict[str, set[str]],
    root: str = ROOT,
) -> None:
    with open(path, "r", encoding="utf-8", errors="replace") as fp:
        text = fp.read()
    lines = text.splitlines()
    in_fence = False
    fence_start = 0
    in_frontmatter = False
    ref_defs: dict[str, tuple[int, str]] = {}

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
        m_ref = MD_REF_DEF_RE.match(line)
        if m_ref:
            ref_defs[m_ref.group(1).strip().lower()] = (lineno, m_ref.group(2).strip())

    in_fence = False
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
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.endswith(" ") or line.endswith("\t"):
            errors.append(f"{rel(path, root)}:{lineno}: trailing whitespace")
        if HTML_TAG_RE.search(line):
            errors.append(f"{rel(path, root)}:{lineno}: raw HTML tag found (Markdown-only policy)")
        # Mask inline code spans before scanning Markdown links.
        clean_line = re.sub(r"`[^`]*`", "", line)
        for match in MD_INLINE_LINK_RE.finditer(clean_line):
            _validate_md_target(path, lineno, match.group(1), anchor_cache, errors, root)
        for match in MD_REF_USE_RE.finditer(clean_line):
            ref_id = (match.group(2) or match.group(1)).strip().lower()
            if ref_id not in ref_defs:
                errors.append(f"{rel(path, root)}:{lineno}: undefined reference link '[{ref_id}]'")

    for _, (rline, rtarget) in ref_defs.items():
        _validate_md_target(path, rline, rtarget, anchor_cache, errors, root)

    if in_fence:
        errors.append(f"{rel(path, root)}:{fence_start}: unclosed fenced code block")


def check_privacy(paths: list[str], errors: list[str], root: str = ROOT) -> None:
    for p in paths:
        r = rel(p, root)
        if r in ("tools/lint_repo.py", "tools/tests/test_lint_and_audits.py"):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as fp:
            text = fp.read()
        for lineno, line in enumerate(text.splitlines(), 1):
            for rx, label in PRIVACY_PATTERNS:
                if rx.search(line):
                    errors.append(f"{r}:{lineno}: privacy scan hit ({label})")


def check_legacy_names(paths: list[str], errors: list[str], root: str = ROOT) -> None:
    for p in paths:
        r = rel(p, root)
        if any(r == pref or r.startswith(pref) for pref in LEGACY_ALLOW_PREFIXES):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as fp:
            text = fp.read()
        for lineno, line in enumerate(text.splitlines(), 1):
            m = LEGACY_NAME_RE.search(line)
            if m:
                errors.append(f"{r}:{lineno}: legacy name '{m.group(1)}' outside compatibility paths")


def _is_dockerfile(base: str) -> bool:
    return base == "Dockerfile" or base.startswith("Dockerfile.")


def check_spdx_headers(paths: list[str], errors: list[str], root: str = ROOT) -> None:
    """Require SPDX-License-Identifier and SPDX-FileCopyrightText in top 15 lines of code files."""
    for p in paths:
        base = os.path.basename(p)
        ext = os.path.splitext(p)[1]
        if (
            ext not in SPDX_CODE_EXTS
            and base not in SPDX_CODE_NAMES
            and not _is_dockerfile(base)
            and not p.endswith(".hip.h")
        ):
            continue
        with open(p, "r", encoding="utf-8", errors="replace") as fp:
            lines = fp.read().splitlines()[:15]
        head = "\n".join(lines)
        r = rel(p, root)
        if not SPDX_LICENSE_RE.search(head):
            errors.append(f"{r}: missing or invalid SPDX-License-Identifier header in top 15 lines")
        if not SPDX_COPYRIGHT_RE.search(head):
            errors.append(f"{r}: missing or invalid SPDX-FileCopyrightText header in top 15 lines")


def check_scripts(root: str, errors: list[str]) -> None:
    sh_files = collect(["install.sh", "tools/*.sh"], root)
    for p in sh_files:
        res = subprocess.run(["bash", "-n", p], capture_output=True, text=True)
        if res.returncode != 0:
            errors.append(f"{rel(p, root)}: bash syntax error: {res.stderr.strip()}")

    py_files = collect(["tools/*.py", "tools/tests/*.py"], root)
    with tempfile.TemporaryDirectory() as td:
        pyc_out = os.path.join(td, "check.pyc")
        for p in py_files:
            try:
                py_compile.compile(p, cfile=pyc_out, doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append(f"{rel(p, root)}: python syntax error: {exc}")


def run_lint(
    root: str = ROOT,
    privacy: bool = False,
    legacy_names: bool = False,
) -> tuple[list[str], int, int]:
    errors: list[str] = []
    tracked = git_tracked_files(root)
    if tracked is not None:
        md_files = [p for p in tracked if p.endswith(".md")]
        all_source_files = [
            p
            for p in tracked
            if (
                os.path.splitext(p)[1] in SOURCE_ASCII_EXTS
                or os.path.basename(p) in SOURCE_ASCII_NAMES
                or _is_dockerfile(os.path.basename(p))
            )
        ]
    else:
        md_files = collect([
            "README.md",
            "CONTRIBUTING.md",
            "CONTRIBUTORS.md",
            "CHANGELOG.md",
            "SECURITY.md",
            "docs/**/*.md",
            "examples/**/*.md",
            "plugins/**/*.md",
            ".gitea/**/*.md",
        ], root)
        all_source_files = sorted(
            set(md_files)
            | set(collect([
                "NOTICE",
                "CMakeLists.txt",
                "Dockerfile",
                "Dockerfile.*",
                "cmake/*.cmake",
                "cmake/*.in",
                "examples/**/*.yaml",
                "examples/**/*.yml",
                "examples/**/*.sh",
                ".gitea/**/*.yml",
                ".forgejo/workflows/*.yml",
                "install.sh",
                "tools/*.sh",
                "tools/*.py",
                "tools/tests/*.py",
                "common/**/*.[ch]",
                "common/**/*.cc",
                "common/**/*.cpp",
                "common/**/*.hpp",
                "common/**/*.hip",
                "plugins/**/CMakeLists.txt",
                "plugins/**/*.[ch]",
                "plugins/**/*.cc",
                "plugins/**/*.cpp",
                "plugins/**/*.hpp",
                "plugins/**/*.hip",
                "plugins/**/*.inc",
            ], root))
        )
    ascii_files = [p for p in all_source_files if rel(p, root) not in ASCII_ALLOWLIST]

    anchor_cache: dict[str, set[str]] = {}
    for p in ascii_files:
        check_ascii_and_eol(p, errors, root)
    for p in md_files:
        check_markdown(p, errors, anchor_cache, root)
    check_spdx_headers(all_source_files, errors, root)
    check_scripts(root, errors)
    if privacy:
        check_privacy(ascii_files, errors, root)
    if legacy_names:
        check_legacy_names(ascii_files, errors, root)
    return errors, len(md_files), len(ascii_files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lint Markdown docs, heading anchors, ASCII hygiene, and scripts.")
    ap.add_argument("--root", default=ROOT, help="Repository root directory")
    ap.add_argument("--privacy", action="store_true", help="Enable internal hostname / mount-path privacy scan")
    ap.add_argument("--legacy-names", action="store_true", help="Flag legacy exl3i/exl3quant names outside allowlist")
    args = ap.parse_args(argv)

    errors, n_md, n_ascii = run_lint(args.root, privacy=args.privacy, legacy_names=args.legacy_names)
    if errors:
        for err in errors:
            print(f"LINT ERROR: {err}", file=sys.stderr)
        print(f"FAILED: {len(errors)} lint error(s).", file=sys.stderr)
        return 1

    print(f"LINT OK: {n_md} Markdown file(s), {n_ascii} ASCII/hygiene file(s) clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
