#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42
"""release_notes_draft.py -- generate a structured release-notes draft and contributor list.

Reads git history between <prev-tag> and <head-ref> and produces an ASCII-clean Markdown
draft matching CHANGELOG.md conventions, with Codeberg contributor links.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

KNOWN_HANDLES = {
    "keptn42": ("keptn42", "https://codeberg.org/keptn42"),
    "hero422": ("Hero422", "https://codeberg.org/Hero422"),
    "theherobrine422": ("Hero422", "https://codeberg.org/Hero422"),
    "rkcth": ("rkcth", "https://codeberg.org/rkcth"),
    "krisf": ("krisf", "https://codeberg.org/krisf"),
    "code000": ("Code000", "https://github.com/Code000-211"),
    "dylan johnston": ("Dylan Johnston", "https://github.com/Dyluhn"),
}

COMMIT_TYPES = [
    ("feat", "Added"),
    ("perf", "Performance"),
    ("fix", "Fixed"),
    ("refactor", "Changed"),
    ("build", "Build and Packaging"),
    ("ci", "CI and Tooling"),
    ("test", "Testing"),
    ("docs", "Documentation"),
]


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def detect_prev_tag(repo: Path, head_ref: str = "HEAD", exclude_tag: str = "") -> str:
    # Check if head_ref itself already carries a matching tag; if so, walk from its parent.
    exact = subprocess.run(
        ["git", "-C", str(repo), "describe", "--tags", "--exact-match", head_ref],
        capture_output=True,
        text=True,
        check=False,
    )
    search_ref = f"{head_ref}^" if (exact.returncode == 0 and (not exclude_tag or exact.stdout.strip() == exclude_tag)) else head_ref
    res = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "describe",
            "--tags",
            "--abbrev=0",
            "--match",
            "ktq-*",
            "--match",
            "exl3-*",
            search_ref,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return res.stdout.strip()
    return ""


def collect_contributors(repo: Path, rev_range: str) -> list[tuple[str, int, str]]:
    """Return sorted list of (display_name, commit_count, markdown_link)."""
    raw = _git(repo, "log", "--no-merges", "--format=%an", rev_range)
    counts: dict[str, int] = {}
    display_for: dict[str, str] = {}
    url_for: dict[str, str] = {}

    for line in raw.splitlines():
        name = line.strip()
        if not name:
            continue
        key = name.lower()
        if key in KNOWN_HANDLES:
            disp, url = KNOWN_HANDLES[key]
            canon = disp.lower()
            counts[canon] = counts.get(canon, 0) + 1
            display_for[canon] = disp
            url_for[canon] = url
        else:
            counts[key] = counts.get(key, 0) + 1
            display_for[key] = name
            url_for[key] = ""

    items = []
    for k, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], display_for[kv[0]].lower())):
        disp = display_for[k]
        url = url_for[k]
        md = f"[@{disp}]({url})" if url and "codeberg.org" in url else (
            f"[{disp}]({url})" if url else disp
        )
        items.append((disp, cnt, md))
    return items


def collect_commits(repo: Path, rev_range: str) -> dict[str, list[str]]:
    raw = _git(repo, "log", "--no-merges", "--format=%h %s", rev_range)
    groups: dict[str, list[str]] = {label: [] for _, label in COMMIT_TYPES}
    groups["Other"] = []
    type_map = dict(COMMIT_TYPES)

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        if len(parts) != 2:
            continue
        sha, subj = parts
        m = re.match(r"^([a-z]+)(?:\([^)]+\))?!?:\s*(.+)$", subj)
        if m and m.group(1) in type_map:
            groups[type_map[m.group(1)]].append(f"- {subj} (`{sha}`)")
        else:
            groups["Other"].append(f"- {subj} (`{sha}`)")
    return groups


def render_notes(
    repo: Path,
    version: str,
    prev_tag: str,
    head_ref: str = "HEAD",
    arch_tag: str = "linux-x86_64-gfx1201",
    radiance_image: str = "stilldeadcode/radiance:2.5.0",
) -> str:
    rev_range = f"{prev_tag}..{head_ref}" if prev_tag else head_ref
    contributors = collect_contributors(repo, rev_range)
    groups = collect_commits(repo, rev_range)

    lines = [
        f"# {version}",
        "",
        f"Target stock Radiance runtime: `{radiance_image}`.",
        f"Release artifact: `radiance-ktq-oot-{version}-{arch_tag}.tar.gz` (plus `.sha256`).",
        "",
    ]
    if prev_tag:
        lines.append(f"Changes since `{prev_tag}`:")
        lines.append("")

    for _, label in COMMIT_TYPES + [("", "Other")]:
        entries = groups.get(label) or []
        if not entries:
            continue
        lines.append(f"## {label}")
        lines.append("")
        lines.extend(entries)
        lines.append("")

    lines.append("## Contributors")
    lines.append("")
    if contributors:
        for _disp, cnt, md in contributors:
            unit = "commit" if cnt == 1 else "commits"
            lines.append(f"- {md} ({cnt} {unit})")
    else:
        lines.append("- None recorded in this range.")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Generate a release-notes draft from git history.")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--version", required=True)
    ap.add_argument("--prev-tag", default="")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--arch", default="linux-x86_64-gfx1201")
    ap.add_argument("--image", default="stilldeadcode/radiance:2.5.0")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv[1:])

    repo = Path(args.repo).resolve()
    prev_tag = args.prev_tag or detect_prev_tag(repo, args.head, exclude_tag=args.version)
    text = render_notes(
        repo=repo,
        version=args.version,
        prev_tag=prev_tag,
        head_ref=args.head,
        arch_tag=args.arch,
        radiance_image=args.image,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote release notes draft: {out_path}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
