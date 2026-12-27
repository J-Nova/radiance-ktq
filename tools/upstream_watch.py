#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Detect new StillDeadcode/radiance releases and analyze OOT ABI and header impact.

Optionally opens a deduplicated tracking issue and an automated Draft port PR
on Forgejo. Uses Python 3 standard library only.

Subcommands:
  check   Compare the latest upstream tag (and optional Docker Hub tag) to radiance-target.json.
  report  Generate a pure-ASCII Markdown impact report from an upstream git checkout.
  sync    Check the latest release, build the impact report, open a tracking issue,
          and optionally open a Draft port PR.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bump_radiance_version  # noqa: E402
import validate_ci_configs  # noqa: E402

FORGEJO_API = "https://git.radiance.stilldeadco.de/api/v1"
DOCKER_HUB_TAG_API = "https://hub.docker.com/v2/repositories/{repo}/tags/{tag}"
ABI_DEFINE_RE = re.compile(r"^\s*#\s*define\s+RAD_ABI_VERSION\s+(\d+)u?\b", re.MULTILINE)
CONFIG_FLAG_RE = re.compile(r'^\+.*"(?:--)([a-z][a-z0-9-]{2,})"', re.MULTILINE)
SEMVER_TAG_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")

# Forgejo ktquant/radiance-ktq label IDs (attached via POST /issues/<N>/labels).
LABEL_FEATURE = 12
LABEL_PACKAGING = 15
LABEL_NEEDS_HW = 14


def parse_semver(tag: str) -> tuple[int, int, int] | None:
    m = SEMVER_TAG_RE.match(tag.strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def parse_abi_version(header_text: str) -> int | None:
    m = ABI_DEFINE_RE.search(header_text)
    return int(m.group(1)) if m else None


def _http_json(url: str, *, token: str = "", method: str = "GET", payload: dict | None = None) -> tuple[int, object]:
    headers = {"User-Agent": "radiance-ktq-upstream-watch"}
    if token:
        headers["Authorization"] = f"token {token}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, (json.loads(raw) if raw else None)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = raw
        return exc.code, parsed


def check_docker_tag(image_repo: str, tag: str) -> bool:
    url = DOCKER_HUB_TAG_API.format(repo=image_repo, tag=tag)
    status, _ = _http_json(url)
    return status == 200


def fetch_latest_upstream_release(upstream_repo: str, token: str = "") -> dict:
    """Return latest stable SemVer tag metadata from Forgejo /tags (falling back to /releases)."""
    status, data = _http_json(f"{FORGEJO_API}/repos/{upstream_repo}/tags?limit=25", token=token)
    if status == 200 and isinstance(data, list):
        candidates: list[tuple[tuple[int, int, int], dict]] = []
        for tag_obj in data:
            name = str(tag_obj.get("name", "")).strip()
            sv = parse_semver(name)
            if not sv:
                continue
            commit_info = tag_obj.get("commit") or {}
            candidates.append((
                sv,
                {
                    "tag_name": name,
                    "published_at": str(commit_info.get("created") or ""),
                    "commit_sha": str(commit_info.get("sha") or ""),
                },
            ))
        if candidates:
            candidates.sort(key=lambda pair: pair[0], reverse=True)
            return candidates[0][1]

    status_r, data_r = _http_json(f"{FORGEJO_API}/repos/{upstream_repo}/releases?limit=10", token=token)
    if status_r == 200 and isinstance(data_r, list):
        for rel in data_r:
            if rel.get("draft") or rel.get("prerelease"):
                continue
            tag = str(rel.get("tag_name", "")).strip()
            if parse_semver(tag):
                return rel
    raise RuntimeError(
        f"Failed to query {upstream_repo} tags (HTTP {status}) or releases (HTTP {status_r})"
    )


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def _git_show(repo: Path, ref: str, relpath: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{relpath}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout if res.returncode == 0 else ""


def analyze_upstream_diff(
    upstream_repo_dir: Path,
    from_ref: str,
    to_ref: str,
    vendored_headers: list[dict],
) -> dict:
    """Analyze git diff between from_ref and to_ref in an upstream Radiance checkout."""
    old_abi = parse_abi_version(_git_show(upstream_repo_dir, from_ref, "abi/rad_abi.h"))
    new_abi = parse_abi_version(_git_show(upstream_repo_dir, to_ref, "abi/rad_abi.h"))

    name_status_raw = _git(upstream_repo_dir, "diff", "--name-status", f"{from_ref}..{to_ref}")
    changed_files: list[tuple[str, str]] = []
    for line in name_status_raw.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            changed_files.append((parts[0], parts[-1]))

    abi_files = [f for _, f in changed_files if f.startswith("abi/")]
    arch_common_files = [f for _, f in changed_files if f.startswith("arch/common/")]
    libr4d_files = [f for _, f in changed_files if f.startswith("libr4d/")]
    tracked_arch_prefixes = (
        "arch/qwen4",
        "arch/qwen35",
        "arch/gemma4",
        "arch/bailing",
        "arch/nemotron",
        "arch/ricursive",
        "arch/hy",
        "arch/deepseek",
        "arch/museglimmer",
        "arch/mistrallarge5",
        "arch/nemochonk",
    )
    arch_files = [
        f for _, f in changed_files
        if any(f.startswith(pfx) for pfx in tracked_arch_prefixes)
    ]

    vendored_hits: list[dict] = []
    changed_set = {f for _, f in changed_files}
    for entry in vendored_headers:
        up = str(entry.get("upstream", ""))
        loc = str(entry.get("local", ""))
        if up in changed_set:
            vendored_hits.append({"local": loc, "upstream": up})

    # Inspect ABI layout rows added/removed in abi/rad_abi_layout_rows.h.
    abi_layout_diff = _git(
        upstream_repo_dir, "diff", "-U0", f"{from_ref}..{to_ref}", "--", "abi/rad_abi_layout_rows.h"
    )
    added_abi_rows = [
        line[1:].strip()
        for line in abi_layout_diff.splitlines()
        if line.startswith("+ABI_")
    ]
    removed_abi_rows = [
        line[1:].strip()
        for line in abi_layout_diff.splitlines()
        if line.startswith("-ABI_")
    ]

    # Inspect new CLI/YAML flags in core/config.cpp vs validate_ci_configs.py allowlists.
    cfg_diff = _git(
        upstream_repo_dir, "diff", "-U0", f"{from_ref}..{to_ref}", "--", "core/config.cpp"
    )
    known_keys = (
        validate_ci_configs.ALLOWED_MODEL_KEYS
        | validate_ci_configs.ALLOWED_SERVER_KEYS
        | validate_ci_configs.ALLOWED_MEMORY_KEYS
    )
    new_cfg_flags = sorted(
        {m.group(1) for m in CONFIG_FLAG_RE.finditer(cfg_diff) if m.group(1) not in known_keys}
    )

    commits_raw = _git(upstream_repo_dir, "log", "--oneline", f"{from_ref}..{to_ref}")
    commits = [line.strip() for line in commits_raw.splitlines() if line.strip()]

    return {
        "from_ref": from_ref,
        "to_ref": to_ref,
        "old_abi": old_abi,
        "new_abi": new_abi,
        "abi_bumped": (old_abi is not None and new_abi is not None and old_abi != new_abi),
        "total_changed_files": len(changed_files),
        "commits": commits,
        "abi_files": abi_files,
        "added_abi_rows": added_abi_rows,
        "removed_abi_rows": removed_abi_rows,
        "arch_common_files": arch_common_files,
        "vendored_hits": vendored_hits,
        "arch_files": arch_files,
        "libr4d_files": libr4d_files,
        "new_config_flags": new_cfg_flags,
    }


def classify_risk(analysis: dict) -> dict:
    """Classify upstream Radiance update risk for Modus-1/2 release automation.

    Returns {"level": "low"|"medium"|"high", "reasons": list[str]}.
      - high: vendored headers touched, removed ABI layout rows, or unknown ABI
      - medium: ABI bumped, new config flags, or core abi/arch/libr4d changes
      - low: none of the above (pure upstream maintenance/runtime update)
    """
    high_reasons: list[str] = []
    med_reasons: list[str] = []

    if analysis.get("new_abi") is None:
        high_reasons.append("unable to parse RAD_ABI_VERSION in upstream tag")
    if analysis.get("vendored_hits"):
        names = ", ".join(h["local"] for h in analysis["vendored_hits"])
        high_reasons.append(f"vendored headers changed upstream ({names})")
    if analysis.get("removed_abi_rows"):
        high_reasons.append(
            f"{len(analysis['removed_abi_rows'])} ABI layout row(s) removed in rad_abi_layout_rows.h"
        )

    if analysis.get("abi_bumped"):
        med_reasons.append(
            f"Plugin ABI bumped ({analysis.get('old_abi')} -> {analysis.get('new_abi')})"
        )
    if analysis.get("abi_files"):
        med_reasons.append(f"{len(analysis['abi_files'])} abi/ file(s) changed")
    if analysis.get("arch_common_files"):
        med_reasons.append(f"{len(analysis['arch_common_files'])} arch/common/ file(s) changed")
    if analysis.get("arch_files"):
        med_reasons.append(f"{len(analysis['arch_files'])} tracked reference arch file(s) changed")
    if analysis.get("libr4d_files"):
        med_reasons.append(f"{len(analysis['libr4d_files'])} libr4d/ file(s) changed")
    if analysis.get("new_config_flags"):
        med_reasons.append(f"{len(analysis['new_config_flags'])} new config key(s) detected")

    if high_reasons:
        return {"level": "high", "reasons": high_reasons + med_reasons}
    if med_reasons:
        return {"level": "medium", "reasons": med_reasons}
    return {"level": "low", "reasons": ["no ABI, vendored header, schema, or tracked arch changes detected"]}


def render_impact_report(
    analysis: dict,
    *,
    target_version: str,
    docker_image_ready: bool | None = None,
) -> str:
    old_abi = analysis["old_abi"]
    new_abi = analysis["new_abi"]
    risk = classify_risk(analysis)
    risk_badge = risk["level"].upper()
    abi_line = (
        f"ABI `{old_abi}` -> **`{new_abi}`** (ABI bump required across all 24 OOT plugins)"
        if analysis["abi_bumped"]
        else f"ABI `{new_abi}` (unchanged from `{old_abi}`)"
    )

    lines = [
        f"Automated upstream impact report for **Radiance `v{target_version}`** (`{analysis['from_ref']}..{analysis['to_ref']}`).",
        "",
        "## Summary",
        f"- **Risk level:** **`{risk_badge}`** ({'; '.join(risk['reasons'])})",
        f"- **Plugin ABI:** {abi_line}",
        f"- **Changed upstream files:** `{analysis['total_changed_files']}`",
        f"- **Commits in range:** `{len(analysis['commits'])}`",
    ]
    if docker_image_ready is not None:
        img_status = "available" if docker_image_ready else "not yet published (wait for Docker image before VM GPU gate)"
        lines.append(f"- **Stock Docker image (`stilldeadcode/radiance:{target_version}`):** {img_status}")

    lines.extend(["", "## High-Priority OOT Impact Checks"])

    if analysis["abi_files"]:
        lines.append(f"- **`abi/` changed ({len(analysis['abi_files'])}):** " + ", ".join(f"`{f}`" for f in analysis["abi_files"]))
    else:
        lines.append("- **`abi/` changed:** None")

    if analysis["added_abi_rows"] or analysis["removed_abi_rows"]:
        lines.append(
            f"- **`rad_abi_layout_rows.h` delta:** `+{len(analysis['added_abi_rows'])}` / `-{len(analysis['removed_abi_rows'])}` rows"
        )
        for row in analysis["added_abi_rows"][:15]:
            lines.append(f"  - added: `{row}`")
        if len(analysis["added_abi_rows"]) > 15:
            lines.append(f"  - ... (+{len(analysis['added_abi_rows']) - 15} more added rows)")
        for row in analysis["removed_abi_rows"][:15]:
            lines.append(f"  - removed: `{row}`")

    if analysis["vendored_hits"]:
        lines.append("- **Vendored headers touched upstream (manual 3-way sync needed):**")
        for hit in analysis["vendored_hits"]:
            lines.append(f"  - `{hit['local']}` <- `{hit['upstream']}`")
    else:
        lines.append("- **Vendored headers touched upstream:** None (all tracked vendored headers unchanged)")

    if analysis["arch_common_files"]:
        lines.append("- **`arch/common/` changed:** " + ", ".join(f"`{f}`" for f in analysis["arch_common_files"][:20]))
    else:
        lines.append("- **`arch/common/` changed:** None")

    if analysis["arch_files"]:
        lines.append("- **Tracked reference architectures changed:** " + ", ".join(f"`{f}`" for f in analysis["arch_files"][:20]))
    else:
        lines.append("- **Tracked reference architectures changed:** None")

    if analysis["libr4d_files"]:
        lines.append(
            f"- **`libr4d/` changed ({len(analysis['libr4d_files'])}):** "
            + ", ".join(f"`{f}`" for f in analysis["libr4d_files"][:15])
            + (f" (+{len(analysis['libr4d_files']) - 15} more)" if len(analysis["libr4d_files"]) > 15 else "")
        )
    else:
        lines.append("- **`libr4d/` changed:** None")

    if analysis["new_config_flags"]:
        lines.append(
            "- **Candidate new config keys for `tools/validate_ci_configs.py`:** "
            + ", ".join(f"`{k}`" for k in analysis["new_config_flags"][:20])
        )

    lines.extend([
        "",
        "## Acceptance Checklist",
        f"- [ ] Run `python3 tools/bump_radiance_version.py --version {target_version} --abi {new_abi or old_abi}` and review ABI/header diff",
        "- [ ] Sync any touched vendored headers and mirror relevant upstream architecture/kernel bugfixes",
        "- [ ] CPU CI green on port PR (GCC + Clang `HIP=OFF`, `ctest -L host`, `rad-schemas` `0 disagree`, 16 isolated builds, `lint_repo.py --privacy`)",
        f"- [ ] Extract `stilldeadcode/radiance:{target_version}` SDK and run full `tools/auto_release_gate.sh` (`verify_oot.sh`, `radisa`, `package_release.sh`, `smoke_docker_oot.sh --tarball`)",
        "- [ ] Live RDNA 4 smoke / parity gate PASS on affected Tier 1 / Tier 2 models",
        "- [ ] Update `CHANGELOG.md` (with per-contributor summaries and `CONTRIBUTORS.md` link), `README.md`, and cut release after maintainer approval",
    ])
    return "\n".join(lines) + "\n"


def _find_open_issue_by_title(repo_slug: str, title: str, token: str) -> int | None:
    status, data = _http_json(
        f"{FORGEJO_API}/repos/{repo_slug}/issues?state=open&type=issues&limit=50",
        token=token,
    )
    if status != 200 or not isinstance(data, list):
        return None
    for item in data:
        if item.get("title") == title:
            return int(item["number"])
    return None


def _find_open_pr_by_head(repo_slug: str, head_branch: str, token: str) -> int | None:
    status, data = _http_json(
        f"{FORGEJO_API}/repos/{repo_slug}/pulls?state=open&limit=50",
        token=token,
    )
    if status != 200 or not isinstance(data, list):
        return None
    for item in data:
        if item.get("head", {}).get("ref") == head_branch:
            return int(item["number"])
    return None


def cmd_check(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    target = bump_radiance_version.load_target(root)
    cur_ver = str(target["radiance_version"])
    cur_abi = int(target["radiance_abi"])
    upstream_repo = str(target.get("upstream_repo", "radiance/radiance-ro"))
    token = os.environ.get(args.token_env, "") if args.token_env else ""

    rel = fetch_latest_upstream_release(upstream_repo, token=token)
    latest_tag = str(rel["tag_name"]).strip()
    latest_ver = latest_tag.lstrip("v")
    cur_t = parse_semver(cur_ver)
    lat_t = parse_semver(latest_ver)
    has_update = bool(cur_t and lat_t and lat_t > cur_t)

    docker_ready: bool | None = None
    if args.check_docker:
        docker_ready = check_docker_tag("stilldeadcode/radiance", latest_ver)

    result = {
        "current_version": cur_ver,
        "current_abi": cur_abi,
        "latest_tag": latest_tag,
        "latest_version": latest_ver,
        "published_at": rel.get("published_at", ""),
        "update_available": has_update,
        "docker_image_ready": docker_ready,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        state = "NEW_RELEASE_AVAILABLE" if has_update else "UP_TO_DATE"
        print(
            f"{state}: current=v{cur_ver} (ABI {cur_abi}), latest={latest_tag}"
            + (f", docker_ready={docker_ready}" if docker_ready is not None else "")
        )
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write(f"update_available={'true' if has_update else 'false'}\n")
            fh.write(f"current_version={cur_ver}\n")
            fh.write(f"current_abi={cur_abi}\n")
            fh.write(f"latest_tag={latest_tag}\n")
            fh.write(f"latest_version={latest_ver}\n")
            if docker_ready is not None:
                fh.write(f"docker_image_ready={'true' if docker_ready else 'false'}\n")
    if args.exit_nonzero_on_update and has_update:
        return 10
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    target = bump_radiance_version.load_target(root)
    upstream_dir = Path(args.upstream_dir).resolve()
    from_ref = args.from_ref or f"v{target['radiance_version']}"
    to_ref = args.to_ref
    target_ver = args.target_version or to_ref.lstrip("v")

    analysis = analyze_upstream_diff(
        upstream_dir,
        from_ref,
        to_ref,
        list(target.get("vendored_headers") or []),
    )
    docker_ready = check_docker_tag("stilldeadcode/radiance", target_ver) if args.check_docker else None
    md = render_impact_report(analysis, target_version=target_ver, docker_image_ready=docker_ready)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote impact report: {out_path}")
    else:
        sys.stdout.write(md)

    if args.github_output:
        risk = classify_risk(analysis)
        with open(args.github_output, "a", encoding="utf-8") as fh:
            if analysis["new_abi"]:
                fh.write(f"new_abi={analysis['new_abi']}\n")
                fh.write(f"abi_bumped={'true' if analysis['abi_bumped'] else 'false'}\n")
            fh.write(f"risk_level={risk['level']}\n")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    root = Path(args.repo).resolve()
    target = bump_radiance_version.load_target(root)
    cur_ver = str(target["radiance_version"])
    cur_abi = int(target["radiance_abi"])
    upstream_dir = Path(args.upstream_dir).resolve()
    target_ver = args.target_version.lstrip("v")
    from_ref = args.from_ref or f"v{cur_ver}"
    to_ref = args.to_ref or f"v{target_ver}"

    analysis = analyze_upstream_diff(
        upstream_dir,
        from_ref,
        to_ref,
        list(target.get("vendored_headers") or []),
    )
    new_abi = analysis["new_abi"] or cur_abi
    docker_ready = check_docker_tag("stilldeadcode/radiance", target_ver) if args.check_docker else None
    report_md = render_impact_report(analysis, target_version=target_ver, docker_image_ready=docker_ready)

    issue_title = f"Port radiance-ktq to Radiance v{target_ver} (ABI {new_abi})"
    branch_name = f"feat/radiance-{target_ver}-port"
    pr_title = f"WIP: build(abi): port radiance-ktq to Radiance v{target_ver} (ABI {new_abi})"

    if args.dry_run:
        risk = classify_risk(analysis)
        print(f"[dry-run] Issue title : {issue_title}")
        print(f"[dry-run] Port branch : {branch_name}")
        print(f"[dry-run] Draft PR    : {pr_title}")
        print(f"[dry-run] Detected ABI: {cur_abi} -> {new_abi}")
        print(f"[dry-run] Risk level  : {risk['level'].upper()} ({'; '.join(risk['reasons'])})")
        print("\n--- IMPACT REPORT PREVIEW ---\n")
        sys.stdout.write(report_md)
        return 0

    token = os.environ.get(args.token_env, "").strip()
    if not token and args.token_env == "CODEBERG_TOKEN":
        token = os.environ.get("FORGEJO_TOKEN", "").strip()
    if not token:
        print(f"ERROR: environment variable {args.token_env} is required for live sync", file=sys.stderr)
        return 2

    repo_slug = args.target_repo
    issue_num = _find_open_issue_by_title(repo_slug, issue_title, token)
    if issue_num is None:
        st, resp = _http_json(
            f"{FORGEJO_API}/repos/{repo_slug}/issues",
            token=token,
            method="POST",
            payload={"title": issue_title, "body": report_md, "assignees": ["keptn42"]},
        )
        if st not in (200, 201) or not isinstance(resp, dict):
            print(f"ERROR: failed to create tracking issue: HTTP {st}", file=sys.stderr)
            return 1
        issue_num = int(resp["number"])
        print(f"Created tracking issue #{issue_num}: {issue_title}")
        time.sleep(2.0)
        _http_json(
            f"{FORGEJO_API}/repos/{repo_slug}/issues/{issue_num}/labels",
            token=token,
            method="POST",
            payload={"labels": [LABEL_PACKAGING, LABEL_FEATURE]},
        )
    else:
        print(f"Tracking issue #{issue_num} already open: {issue_title}")

    if args.open_draft_pr:
        existing_pr = _find_open_pr_by_head(repo_slug, branch_name, token)
        if existing_pr is not None:
            print(f"Draft PR #{existing_pr} already open for branch {branch_name}")
            return 0
        risk = classify_risk(analysis)
        pr_body = (
            "## Summary\n\n"
            f"Automated initial version/ABI bump to Radiance `v{target_ver}` (Plugin ABI `{new_abi}`) "
            f"to run CPU CI (`HIP=OFF` GCC + Clang, `rad-schemas`, isolated builds) immediately.\n\n"
            f"- **Automated risk classification:** **`{risk['level'].upper()}`** ({'; '.join(risk['reasons'])})\n"
            f"- Ref: #{issue_num}\n\n"
            "## Changes\n\n"
            f"- Ran `python3 tools/bump_radiance_version.py --version {target_ver} --abi {new_abi}`.\n\n"
            "## Verification\n\n"
            "- Pending automated CPU CI and RDNA 4 GPU release gate (`tools/auto_release_gate.sh` -> "
            "`tools/check_release_ready.py` -> `tools/create_draft_release.py`).\n\n"
            "## Breaking or Config Changes\n\n"
            f"- Targets stock `stilldeadcode/radiance:{target_ver}` (Plugin ABI `{new_abi}`).\n"
        )
        time.sleep(2.0)
        st, resp = _http_json(
            f"{FORGEJO_API}/repos/{repo_slug}/pulls",
            token=token,
            method="POST",
            payload={
                "title": pr_title,
                "head": branch_name,
                "base": "main",
                "assignees": ["keptn42"],
                "body": pr_body,
            },
        )
        if st not in (200, 201) or not isinstance(resp, dict):
            print(f"ERROR: failed to open Draft PR: HTTP {st}", file=sys.stderr)
            return 1
        pr_num = int(resp["number"])
        print(f"Opened Draft PR #{pr_num}: {pr_title}")
        time.sleep(2.0)
        _http_json(
            f"{FORGEJO_API}/repos/{repo_slug}/issues/{pr_num}/labels",
            token=token,
            method="POST",
            payload={"labels": [LABEL_PACKAGING, LABEL_NEEDS_HW]},
        )

    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Watch upstream Radiance releases and analyze OOT impact.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check latest upstream Radiance release vs radiance-target.json")
    p_chk.add_argument("--repo", default=str(REPO_ROOT))
    p_chk.add_argument("--check-docker", action="store_true")
    p_chk.add_argument("--json", action="store_true")
    p_chk.add_argument("--github-output", default="")
    p_chk.add_argument("--token-env", default="")
    p_chk.add_argument("--exit-nonzero-on-update", action="store_true")
    p_chk.set_defaults(func=cmd_check)

    p_rep = sub.add_parser("report", help="Generate Markdown ABI/header impact report from upstream checkout")
    p_rep.add_argument("--repo", default=str(REPO_ROOT))
    p_rep.add_argument("--upstream-dir", required=True)
    p_rep.add_argument("--from-ref", default="")
    p_rep.add_argument("--to-ref", required=True)
    p_rep.add_argument("--target-version", default="")
    p_rep.add_argument("--check-docker", action="store_true")
    p_rep.add_argument("--out", default="")
    p_rep.add_argument("--github-output", default="")
    p_rep.set_defaults(func=cmd_report)

    p_sync = sub.add_parser("sync", help="Create deduped tracking issue (and optional Draft PR) on Forgejo")
    p_sync.add_argument("--repo", default=str(REPO_ROOT))
    p_sync.add_argument("--upstream-dir", required=True)
    p_sync.add_argument("--target-version", required=True)
    p_sync.add_argument("--from-ref", default="")
    p_sync.add_argument("--to-ref", default="")
    p_sync.add_argument("--target-repo", default="ktquant/radiance-ktq")
    p_sync.add_argument("--token-env", default="CODEBERG_TOKEN")
    p_sync.add_argument("--check-docker", action="store_true")
    p_sync.add_argument("--open-draft-pr", action="store_true")
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.set_defaults(func=cmd_sync)

    args = ap.parse_args(argv[1:])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
