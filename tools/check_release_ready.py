#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Run deterministic pre-tag and pre-draft release readiness checks.

Verifies mandatory release gates before staging a Draft release or tagging:
  1. Target version and ABI sync (bump_radiance_version.py --check)
  2. Configs, workflows, recipes, CHANGELOG.md, and CONTRIBUTORS.md
     (validate_ci_configs.py) plus a section check for --version
  3. Repository hygiene and privacy lint (lint_repo.py --privacy)
  4. Artifact integrity (--tarball, --sha256, plugin-manifest.json, --gate-report)
  5. Risk guardrail (--risk-level low passes; medium/high require opt-in)
  6. Forgejo main HEAD CI status == success (unless --offline)
  7. Forgejo milestone zero-open-issues gate (when --milestone is set)

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
FORGEJO_API = "https://git.radiance.stilldeadco.de/api/v1"

import generate_plugin_manifest  # noqa: E402


def _http_json(url: str, *, token: str = "") -> tuple[int, object]:
    headers = {"User-Agent": "radiance-ktq-release-ready"}
    if token:
        headers["Authorization"] = f"token {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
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


def _run_py_tool(script: Path, *args: str, cwd: Path) -> tuple[bool, str]:
    res = subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    summary = out.splitlines()[-1] if out else f"rc={res.returncode}"
    return res.returncode == 0, summary


def extract_changelog_section(changelog_text: str, version: str) -> str | None:
    """Return the Markdown body for '## <version> (...)' in CHANGELOG.md, or None."""
    pattern = re.compile(rf"^##\s+{re.escape(version)}\s*\([^)]*\)\s*$", re.MULTILINE)
    m = pattern.search(changelog_text)
    if not m:
        return None
    start = m.end()
    nxt = re.search(r"^##\s+", changelog_text[start:], re.MULTILINE)
    end = start + nxt.start() if nxt else len(changelog_text)
    return changelog_text[start:end].strip()


def check_changelog_entry(repo: Path, version: str) -> tuple[bool, str]:
    cl_path = repo / "CHANGELOG.md"
    if not cl_path.is_file():
        return False, "CHANGELOG.md missing"
    text = cl_path.read_text(encoding="utf-8")
    sec = extract_changelog_section(text, version)
    if not sec:
        return False, f"CHANGELOG.md missing heading '## {version} (YYYY-MM-DD)'"
    missing: list[str] = []
    if "### Contributors" not in sec and "## Contributors" not in sec:
        missing.append("Contributors section")
    if "CONTRIBUTORS.md" not in sec:
        missing.append("CONTRIBUTORS.md link")
    if "Full Changelog:" not in sec:
        missing.append("Full Changelog link")
    non_ascii = [ch for ch in sec if ord(ch) > 127]
    if non_ascii:
        missing.append(f"pure ASCII ({len(non_ascii)} non-ASCII char(s))")
    if missing:
        return False, f"CHANGELOG section for {version} missing: {', '.join(missing)}"
    return True, f"CHANGELOG section for {version} valid ({len(sec.splitlines())} lines, pure ASCII)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_artifacts(
    tarball_path: Path | None,
    sha_path: Path | None,
    gate_report_path: Path | None,
    *,
    manifest_path: Path | None = None,
    repo: Path = REPO_ROOT,
    require_radisa: bool = False,
) -> tuple[bool, str, dict]:
    meta: dict = {}
    if tarball_path is None:
        return False, "--tarball is required unless --skip-artifact-check is set", meta
    if not tarball_path.is_file():
        return False, f"tarball not found: {tarball_path}", meta
    expected_sha_path = sha_path or Path(f"{tarball_path}.sha256")
    if not expected_sha_path.is_file():
        return False, f"checksum file not found: {expected_sha_path}", meta

    actual_sha = sha256_file(tarball_path)
    sha_line = expected_sha_path.read_text(encoding="utf-8").strip()
    recorded_sha = sha_line.split()[0] if sha_line else ""
    if actual_sha != recorded_sha:
        return False, f"SHA-256 mismatch: file={actual_sha[:16]}... recorded={recorded_sha[:16]}...", meta

    size_bytes = tarball_path.stat().st_size
    meta = {
        "tarball": str(tarball_path),
        "sha256_file": str(expected_sha_path),
        "sha256": actual_sha,
        "size_bytes": size_bytes,
    }

    auto_manifest = tarball_path.parent / "plugin-manifest.json"
    resolved_manifest = manifest_path or (auto_manifest if auto_manifest.is_file() else None)
    if resolved_manifest is not None:
        if not resolved_manifest.is_file():
            return False, f"plugin manifest not found: {resolved_manifest}", meta
        try:
            rad_ver, rad_abi = generate_plugin_manifest.load_radiance_target(repo)
            manifest_obj = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return False, f"invalid plugin manifest: {exc}", meta
        m_errs = generate_plugin_manifest.validate_manifest(
            manifest_obj,
            expected_radiance_version=rad_ver,
            expected_radiance_abi=rad_abi,
            expected_tarball_name=tarball_path.name,
            expected_sha256=actual_sha,
        )
        if m_errs:
            return False, "plugin manifest failed: " + "; ".join(m_errs), meta
        meta["manifest_file"] = str(resolved_manifest)

    if gate_report_path is not None:
        if not gate_report_path.is_file():
            return False, f"gate report JSON not found: {gate_report_path}", meta
        try:
            rep = json.loads(gate_report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return False, f"invalid gate report JSON: {exc}", meta
        problems: list[str] = []
        if not rep.get("overall_pass"):
            problems.append("overall_pass != true")
        if rep.get("verify_oot") != "PASS":
            problems.append(f"verify_oot={rep.get('verify_oot')}")
        if rep.get("smoke_docker") != "PASS":
            problems.append(f"smoke_docker={rep.get('smoke_docker')}")
        if rep.get("sha256") and rep.get("sha256") != actual_sha:
            problems.append("gate report sha256 does not match tarball")
        radisa_st = rep.get("radisa_status")
        if radisa_st == "FAIL":
            problems.append("radisa_status=FAIL")
        if require_radisa and radisa_st != "PASS":
            problems.append(f"radisa_status={radisa_st} (required PASS)")
        if require_radisa and rep.get("isolated_builds") != "PASS":
            problems.append(f"isolated_builds={rep.get('isolated_builds')} (required PASS)")
        if problems:
            return False, "gate report failed: " + "; ".join(problems), meta
        meta["gate_report"] = rep

    return True, f"tarball OK ({size_bytes} bytes, sha256={actual_sha[:16]}...)", meta


def check_risk_gate(risk_level: str, *, allow_medium: bool, allow_high: bool) -> tuple[bool, str]:
    lvl = (risk_level or "low").strip().lower()
    if lvl == "low":
        return True, "risk=LOW (auto-eligible for Draft staging)"
    if lvl == "medium":
        if allow_medium or allow_high:
            return True, "risk=MEDIUM (explicitly allowed via --allow-medium-risk)"
        return False, "risk=MEDIUM requires maintainer review (--allow-medium-risk)"
    if lvl == "high":
        if allow_high:
            return True, "risk=HIGH (explicitly allowed via --allow-high-risk)"
        return False, "risk=HIGH blocked by safety guardrail (vendored/ABI removal; review required)"
    return False, f"unknown risk level: {risk_level!r}"


def check_remote_ci(repo_slug: str, commit_sha: str, token: str) -> tuple[bool, str]:
    st, data = _http_json(f"{FORGEJO_API}/repos/{repo_slug}/commits/{commit_sha}/status", token=token)
    if st != 200 or not isinstance(data, dict):
        return False, f"failed to query commit status for {commit_sha[:12]} (HTTP {st})"
    state = str(data.get("state", "unknown"))
    statuses = data.get("statuses") or []
    ok_cnt = sum(1 for s in statuses if s.get("status") == "success")
    skip_cnt = sum(1 for s in statuses if s.get("status") == "skipped")
    non_ok = [
        f"{s.get('context')}={s.get('status')}"
        for s in statuses
        if s.get("status") not in ("success", "skipped")
    ]
    if state != "success" or non_ok or ok_cnt == 0:
        detail = ", ".join(non_ok[:6]) if non_ok else f"state={state}, success={ok_cnt}, skipped={skip_cnt}"
        return False, f"Forgejo CI not green on {commit_sha[:12]}: {detail}"
    skip_note = f", {skip_cnt} skipped" if skip_cnt else ""
    return True, f"Forgejo CI green on {commit_sha[:12]} ({ok_cnt} success{skip_note})"


def check_remote_milestone(repo_slug: str, milestone_title: str, token: str) -> tuple[bool, str]:
    st, data = _http_json(f"{FORGEJO_API}/repos/{repo_slug}/milestones?state=all&limit=50", token=token)
    if st != 200 or not isinstance(data, list):
        return False, f"failed to query milestones (HTTP {st})"
    for ms in data:
        if ms.get("title") == milestone_title:
            open_cnt = int(ms.get("open_issues", -1))
            closed_cnt = int(ms.get("closed_issues", 0))
            if open_cnt != 0:
                return False, f"milestone '{milestone_title}' has {open_cnt} open issue(s) (must be 0)"
            return True, f"milestone '{milestone_title}' ready (open=0, closed={closed_cnt})"
    return False, f"milestone '{milestone_title}' not found on {repo_slug}"


def evaluate_release_readiness(args: argparse.Namespace) -> dict:
    repo = Path(args.repo).resolve()
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    # 1. Target ABI sync
    ok, detail = _run_py_tool(repo / "tools/bump_radiance_version.py", "--repo", str(repo), "--check", cwd=repo)
    add("target_sync", ok, detail)

    # 2. Configs, recipes, CHANGELOG structure, and CONTRIBUTORS.md
    ok, detail = _run_py_tool(repo / "tools/validate_ci_configs.py", str(repo), cwd=repo)
    add("validate_ci_configs", ok, detail)

    # 3. Specific version CHANGELOG entry
    ok, detail = check_changelog_entry(repo, args.version)
    add("changelog_entry", ok, detail)

    # 4. Privacy and ASCII lint
    ok, detail = _run_py_tool(repo / "tools/lint_repo.py", "--root", str(repo), "--privacy", cwd=repo)
    add("privacy_lint", ok, detail)

    # 5. Risk guardrail
    ok, detail = check_risk_gate(
        args.risk_level,
        allow_medium=args.allow_medium_risk,
        allow_high=args.allow_high_risk,
    )
    add("risk_guardrail", ok, detail)

    # 6. Artifact integrity
    artifact_meta: dict = {}
    if args.skip_artifact_check:
        add("artifacts", True, "skipped (--skip-artifact-check)")
    else:
        ok, detail, artifact_meta = check_artifacts(
            Path(args.tarball).resolve() if args.tarball else None,
            Path(args.sha256).resolve() if args.sha256 else None,
            Path(args.gate_report).resolve() if args.gate_report else None,
            manifest_path=Path(args.manifest).resolve() if getattr(args, "manifest", "") else None,
            repo=repo,
            require_radisa=args.require_radisa,
        )
        add("artifacts", ok, detail)

    # 7 & 8. Remote Forgejo CI + Milestone checks
    if args.offline:
        add("main_ci", True, "skipped (--offline)")
        if args.milestone:
            add("milestone_gate", True, f"skipped (--offline, milestone={args.milestone})")
    else:
        token = os.environ.get(args.token_env, "").strip()
        if not token and args.token_env == "CODEBERG_TOKEN":
            token = os.environ.get("FORGEJO_TOKEN", "").strip()
        commit_sha = args.commit
        if not commit_sha:
            res = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            commit_sha = res.stdout.strip() if res.returncode == 0 else ""
        if not commit_sha:
            add("main_ci", False, "could not resolve commit SHA")
        else:
            ok, detail = check_remote_ci(args.target_repo, commit_sha, token)
            add("main_ci", ok, detail)
        if args.milestone:
            ok, detail = check_remote_milestone(args.target_repo, args.milestone, token)
            add("milestone_gate", ok, detail)

    overall_ready = all(c["ok"] for c in checks)
    return {
        "version": args.version,
        "ready": overall_ready,
        "checks": checks,
        "artifacts": artifact_meta,
    }


def render_markdown(result: dict) -> str:
    verdict = "READY" if result["ready"] else "BLOCKED"
    lines = [
        f"# Release Readiness Gate: {result['version']} ({verdict})",
        "",
    ]
    for c in result["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"- **[{mark}] `{c['name']}`:** {c['detail']}")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Verify all pre-tag / pre-draft release gates.")
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--version", required=True, help="Release tag version (e.g. ktq-2.13.0-r0.7.8)")
    ap.add_argument("--commit", default="", help="Commit SHA to verify Forgejo CI status (default: HEAD)")
    ap.add_argument("--milestone", default="", help="Forgejo milestone title to enforce open_issues == 0")
    ap.add_argument("--tarball", default="", help="Path to packaged .tar.gz release archive")
    ap.add_argument("--sha256", default="", help="Optional path to .tar.gz.sha256 (default: <tarball>.sha256)")
    ap.add_argument("--manifest", default="", help="Optional path to plugin-manifest.json (auto-detected beside tarball)")
    ap.add_argument("--gate-report", default="", help="Optional path to GATE_REPORT_<ver>.json from auto_release_gate.sh")
    ap.add_argument("--require-radisa", action="store_true", help="Require radisa PASS and isolated_builds PASS in gate report")
    ap.add_argument("--skip-artifact-check", action="store_true", help="Skip tarball/checksum verification (CI dry-run)")
    ap.add_argument("--risk-level", default="low", choices=["low", "medium", "high"], help="Upstream risk classification")
    ap.add_argument("--allow-medium-risk", action="store_true", help="Allow MEDIUM risk release after review")
    ap.add_argument("--allow-high-risk", action="store_true", help="Allow HIGH risk release after manual review")
    ap.add_argument("--target-repo", default="ktquant/radiance-ktq")
    ap.add_argument("--token-env", default="CODEBERG_TOKEN")
    ap.add_argument("--offline", action="store_true", help="Skip remote Forgejo API calls")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument("--out", default="", help="Optional file path to write Markdown report")
    return ap


def main(argv: list[str]) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv[1:])
    result = evaluate_release_readiness(args)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_markdown(result), encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        sys.stdout.write(render_markdown(result))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
