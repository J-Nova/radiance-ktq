#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Generate a structured release-notes draft and contributor summary list.

Reads git history between <prev-tag> and <head-ref> and writes a pure-ASCII
Markdown draft matching CHANGELOG.md conventions with contributor links.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

KNOWN_HANDLES = {
    "keptn42": ("keptn42", "https://codeberg.org/keptn42"),
    "hero": ("Hero422", "https://codeberg.org/Hero422"),
    "hero422": ("Hero422", "https://codeberg.org/Hero422"),
    "theherobrine422": ("Hero422", "https://codeberg.org/Hero422"),
    "rkcth": ("rkcth", "https://codeberg.org/rkcth"),
    "nunze": ("Nunze", "https://codeberg.org/Nunze"),
    "lorenz lamping": ("Nunze", "https://codeberg.org/Nunze"),
    "eddie168": ("eddie168", "https://codeberg.org/eddie168"),
    "eddie168168": ("eddie168", "https://codeberg.org/eddie168"),
    "sergey7210": ("Sergey7210", "https://codeberg.org/Sergey7210"),
    "c_tamas": ("C_Tamas", "https://codeberg.org/C_Tamas"),
    "aex90832": ("aex90832", "https://codeberg.org/aex90832"),
    "krisf": ("krisf", "https://codeberg.org/krisf"),
    "corndog2000": ("corndog2000", "https://codeberg.org/corndog2000"),
    "hazyumps": ("hazyumps", "https://codeberg.org/hazyumps"),
    "hugypufy": ("hugypufy", "https://codeberg.org/hugypufy"),
    "cybermonkey": ("CyberMonkey", "https://codeberg.org/CyberMonkey"),
    "devmilan": ("devmilan", "https://codeberg.org/devmilan"),
    "jintakhan": ("jintakhan", "https://codeberg.org/jintakhan"),
    "hermsi1337": ("Hermsi1337", "https://codeberg.org/Hermsi1337"),
    "code000": ("Code000", "https://github.com/Code000-211"),
    "dylan johnston": ("Dylan Johnston", "https://github.com/Dyluhn"),
    "glowsourceai": ("GlowsourceAI", "https://huggingface.co/GlowsourceAI"),
    "1337hero": ("1337hero", "https://huggingface.co/1337Hero"),
    "goodman-b": ("goodman-b", "https://git.stilldeadco.de/goodman-b"),
    "picoder": ("goodman-b", "https://git.stilldeadco.de/goodman-b"),
    "phrost": ("phrost", "https://git.stilldeadco.de/phrost"),
}

_ASCII_REPLACEMENTS = (
    ("\u2014", "-"),
    ("\u2013", "-"),
    ("\u00b7", "-"),
    ("\u2022", "-"),
    ("\u2026", "..."),
)


def _sanitize_ascii(text: str) -> str:
    for src, dst in _ASCII_REPLACEMENTS:
        text = text.replace(src, dst)
    return text

REPO_WEB_URL = "https://git.stilldeadco.de/ktquant/radiance-ktq"
CONTRIBUTORS_DOC_URL = f"{REPO_WEB_URL}/src/branch/main/CONTRIBUTORS.md"

COMMIT_TYPES = [
    ("feat", "Added"),
    ("perf", "Performance"),
    ("fix", "Fixed"),
    ("refactor", "Changed"),
    ("build", "Build and Packaging"),
    ("ci", "CI and Tooling"),
    ("test", "Testing"),
    ("docs", "Documentation"),
    ("chore", "Maintenance"),
]

REPORTED_BY_RE = re.compile(r"^\s*Reported-by:\s*(.+?)\s*$", re.IGNORECASE)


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


def _normalize_contributor(raw_name: str, fallback_url: str = "") -> tuple[str, str, str]:
    cleaned = raw_name.strip().lstrip("@").strip()
    key = cleaned.lower()
    if key in KNOWN_HANDLES:
        disp, url = KNOWN_HANDLES[key]
        return disp.lower(), disp, url
    return key, cleaned, fallback_url


def _parse_reported_by_value(value: str) -> tuple[str, str]:
    fallback_url = ""
    name = value.strip()
    m = re.search(r"<([^>]+)>", name)
    if m:
        inner = m.group(1).strip()
        if inner.startswith(("http://", "https://")):
            fallback_url = inner
        name = name[: m.start()].strip()
    return name, fallback_url


def collect_contributor_details(repo: Path, rev_range: str) -> list[tuple[str, int, str, list[str]]]:
    """Return sorted list of (display_name, commit_count, markdown_link, summary_subjects)."""
    raw = _git(repo, "log", "--no-merges", "--format=%an%x1f%s%x1f%B%x1e", rev_range)
    counts: dict[str, int] = {}
    reported_counts: dict[str, int] = {}
    display_for: dict[str, str] = {}
    url_for: dict[str, str] = {}
    subjects_for: dict[str, list[str]] = {}

    for rec in raw.split("\x1e"):
        rec = rec.strip()
        if not rec:
            continue
        parts = rec.split("\x1f", 2)
        author_name = parts[0].strip() if len(parts) >= 1 else ""
        subject = _sanitize_ascii(parts[1].strip()) if len(parts) >= 2 else ""
        body = parts[2] if len(parts) >= 3 else ""

        if author_name:
            canon, disp, url = _normalize_contributor(author_name)
            counts[canon] = counts.get(canon, 0) + 1
            display_for[canon] = disp
            if url or canon not in url_for:
                url_for[canon] = url
            if subject and subject not in subjects_for.setdefault(canon, []):
                subjects_for[canon].append(subject)

        for line in body.splitlines():
            m = REPORTED_BY_RE.match(line)
            if not m:
                continue
            rname, rurl = _parse_reported_by_value(m.group(1))
            if not rname:
                continue
            canon, disp, url = _normalize_contributor(rname, rurl)
            counts.setdefault(canon, 0)
            reported_counts[canon] = reported_counts.get(canon, 0) + 1
            display_for.setdefault(canon, disp)
            if url and not url_for.get(canon):
                url_for[canon] = url
            else:
                url_for.setdefault(canon, url)
            if subject and subject not in subjects_for.setdefault(canon, []):
                subjects_for[canon].append(subject)

    items = []
    for k in sorted(
        display_for.keys(),
        key=lambda key: (-counts.get(key, 0), -reported_counts.get(key, 0), display_for[key].lower()),
    ):
        disp = display_for[k]
        cnt = counts.get(k, 0)
        url = url_for.get(k, "")
        md = f"[@{disp}]({url})" if url and ("codeberg.org" in url or "git.stilldeadco.de" in url) else (
            f"[{disp}]({url})" if url else disp
        )
        items.append((disp, cnt, md, subjects_for.get(k, [])))
    return items


def collect_contributors(repo: Path, rev_range: str) -> list[tuple[str, int, str]]:
    """Return sorted list of (display_name, commit_count, markdown_link)."""
    return [
        (disp, cnt, md)
        for disp, cnt, md, _subjects in collect_contributor_details(repo, rev_range)
    ]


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
        subj = _sanitize_ascii(subj)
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
    radiance_image: str = "stilldeadcode/radiance:2.13.0",
) -> str:
    rev_range = f"{prev_tag}..{head_ref}" if prev_tag else head_ref
    contributors = collect_contributor_details(repo, rev_range)
    groups = collect_commits(repo, rev_range)

    pkg_ver = version.removeprefix("ktq-")
    lines = [
        f"# {version}",
        "",
        f"Target stock Radiance runtime: `{radiance_image}`.",
        f"Release artifact: `radiance-ktq-{pkg_ver}-{arch_tag}.tar.gz` (plus `.sha256`).",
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
        for _disp, cnt, md, subjects in contributors:
            shown = subjects[:5]
            summary = "; ".join(shown)
            if len(subjects) > 5:
                summary += f" (+{len(subjects) - 5} more)"
            if cnt > 0:
                unit = "commit" if cnt == 1 else "commits"
                if summary:
                    lines.append(f"- {md} ({cnt} {unit}): {summary}")
                else:
                    lines.append(f"- {md} ({cnt} {unit}): release maintenance")
            else:
                if summary:
                    lines.append(f"- {md} (reported): {summary}")
                else:
                    lines.append(f"- {md} (reported): issue report and review")
    else:
        lines.append("- None recorded in this range.")
    lines.append("")
    lines.append(f"Full contributors list: [CONTRIBUTORS.md]({CONTRIBUTORS_DOC_URL})")
    if prev_tag:
        lines.append(f"Full Changelog: {REPO_WEB_URL}/compare/{prev_tag}...{version}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Generate a release-notes draft from git history.")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--version", required=True)
    ap.add_argument("--prev-tag", default="")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--arch", default="linux-x86_64-gfx1201")
    ap.add_argument("--image", default="stilldeadcode/radiance:2.13.0")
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
