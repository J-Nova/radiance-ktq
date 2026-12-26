#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Stage verified Draft-only Forgejo releases with strict safety checks.

Safety invariants:
  - Runs check_release_ready.py gates first and aborts on any failure.
  - Creates or updates a Forgejo release with draft=true only. Never publishes
    a live release and never pushes git tags.
  - Refuses to modify or overwrite an already-published non-draft release.
  - Validates pure-ASCII release notes and verifies uploaded asset byte sizes.

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bump_radiance_version  # noqa: E402
import check_release_ready  # noqa: E402

FORGEJO_API = "https://git.radiance.stilldeadco.de/api/v1"


def _http_json(
    url: str,
    *,
    token: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, object]:
    headers = {
        "Authorization": f"token {token}",
        "User-Agent": "radiance-ktq-draft-release",
    }
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw) if raw else raw
        except json.JSONDecodeError:
            parsed = raw
        return exc.code, parsed


def build_release_body(
    repo: Path,
    version: str,
    *,
    target_repo: str,
    notes_file: Path | None = None,
    artifact_meta: dict | None = None,
) -> str:
    if notes_file is not None:
        body = notes_file.read_text(encoding="utf-8").strip()
    else:
        cl_text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
        sec = check_release_ready.extract_changelog_section(cl_text, version)
        if not sec:
            raise ValueError(f"CHANGELOG.md has no section for {version}")
        body = sec

    # Expand relative CONTRIBUTORS.md link to absolute repo link for Forgejo release pages.
    contrib_url = f"https://git.radiance.stilldeadco.de/{target_repo}/src/branch/main/CONTRIBUTORS.md"
    body = body.replace("[CONTRIBUTORS.md](CONTRIBUTORS.md)", f"[CONTRIBUTORS.md]({contrib_url})")

    if artifact_meta and artifact_meta.get("tarball") and "## Release Assets" not in body:
        tarball_name = Path(artifact_meta["tarball"]).name
        size_bytes = int(artifact_meta["size_bytes"])
        size_mib = size_bytes / (1024 * 1024)
        sha = str(artifact_meta["sha256"])
        assets_block = (
            "\n\n## Release Assets\n"
            f"- `{tarball_name}` (`{size_bytes:,}` bytes / `{size_mib:.2f} MiB`)\n"
            f"- SHA-256: `{sha}`"
        )
        # Insert before Contributors if present, else append.
        for marker in ("\n### Contributors", "\n## Contributors"):
            if marker in body:
                head, tail = body.split(marker, 1)
                body = head + assets_block + marker + tail
                break
        else:
            body = body + assets_block

    bad = [ch for ch in body if ord(ch) > 127]
    if bad:
        raise ValueError(f"Non-ASCII characters found in release notes: {bad[:10]!r}")
    return body + "\n"


def _find_release_by_tag(repo_slug: str, tag: str, token: str) -> dict | None:
    st, data = _http_json(f"{FORGEJO_API}/repos/{repo_slug}/releases?limit=50", token=token)
    if st != 200 or not isinstance(data, list):
        raise RuntimeError(f"Failed to list releases on {repo_slug}: HTTP {st}")
    for rel in data:
        if str(rel.get("tag_name", "")) == tag:
            return rel
    return None


def _upload_asset_replacing(
    repo_slug: str,
    rel_id: int,
    existing_assets: list[dict],
    file_path: Path,
    token: str,
) -> dict:
    fname = file_path.name
    for att in existing_assets:
        if att.get("name") == fname:
            time.sleep(2.0)
            st_del, _ = _http_json(
                f"{FORGEJO_API}/repos/{repo_slug}/releases/{rel_id}/assets/{att['id']}",
                token=token,
                method="DELETE",
            )
            if st_del not in (200, 204):
                raise RuntimeError(f"Failed to replace existing draft asset {fname}: HTTP {st_del}")

    raw = file_path.read_bytes()
    time.sleep(2.0)
    q = urllib.parse.urlencode({"name": fname})
    req = urllib.request.Request(
        f"{FORGEJO_API}/repos/{repo_slug}/releases/{rel_id}/assets?{q}",
        data=raw,
        method="POST",
        headers={
            "Authorization": f"token {token}",
            "Content-Type": "application/octet-stream",
            "User-Agent": "radiance-ktq-draft-release",
        },
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        att = json.loads(resp.read().decode("utf-8"))
        if int(att.get("size", -1)) != len(raw):
            raise RuntimeError(f"Uploaded size mismatch for {fname}: {att.get('size')} != {len(raw)}")
        return att


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Stage a verified Draft-only release on Forgejo (never publishes live releases)."
    )
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--version", required=True, help="Release tag (e.g. ktq-2.13.0-r0.7.8)")
    ap.add_argument("--name", default="", help="Optional release title")
    ap.add_argument("--target-commitish", default="main", help="Target branch or commit for Draft release")
    ap.add_argument("--commit", default="", help="Commit SHA to check CI status against (default: HEAD)")
    ap.add_argument("--milestone", default="", help="Milestone title to enforce open_issues == 0")
    ap.add_argument("--tarball", default="", help="Path to packaged .tar.gz archive")
    ap.add_argument("--sha256", default="", help="Optional path to .tar.gz.sha256")
    ap.add_argument("--manifest", default="", help="Optional path to plugin-manifest.json (auto-detected beside tarball)")
    ap.add_argument("--gate-report", default="", help="Optional path to GATE_REPORT_<ver>.json")
    ap.add_argument("--notes-file", default="", help="Optional Markdown file override for release body")
    ap.add_argument("--require-radisa", action="store_true", help="Require radisa PASS and isolated_builds PASS")
    ap.add_argument("--skip-artifact-check", action="store_true", help="Skip artifact check (dry-run only)")
    ap.add_argument("--risk-level", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--allow-medium-risk", action="store_true")
    ap.add_argument("--allow-high-risk", action="store_true")
    ap.add_argument("--target-repo", default="ktquant/radiance-ktq")
    ap.add_argument("--token-env", default="CODEBERG_TOKEN")
    ap.add_argument("--offline", action="store_true", help="Skip remote Forgejo checks (dry-run only)")
    ap.add_argument("--dry-run", action="store_true", help="Validate everything and print Draft payload without API writes")
    args = ap.parse_args(argv[1:])

    if not args.dry_run and (args.offline or args.skip_artifact_check):
        print("ERROR: --offline and --skip-artifact-check are only allowed with --dry-run", file=sys.stderr)
        return 2

    repo = Path(args.repo).resolve()
    readiness = check_release_ready.evaluate_release_readiness(args)
    sys.stdout.write(check_release_ready.render_markdown(readiness))
    if not readiness["ready"]:
        print("ABORTED: release readiness checks failed; refusing to stage Draft release.", file=sys.stderr)
        return 1

    target = bump_radiance_version.load_target(repo)
    rel_name = args.name or (
        f"radiance-ktq {args.version} "
        f"(Radiance v{target['radiance_version']}, Plugin ABI {target['radiance_abi']})"
    )
    body = build_release_body(
        repo,
        args.version,
        target_repo=args.target_repo,
        notes_file=Path(args.notes_file).resolve() if args.notes_file else None,
        artifact_meta=readiness.get("artifacts") or None,
    )

    payload = {
        "tag_name": args.version,
        "target_commitish": args.target_commitish,
        "name": rel_name,
        "body": body,
        "draft": True,
        "prerelease": False,
    }
    # Hard Draft-only invariant: never allow non-draft publish through this tool.
    if payload.get("draft") is not True:
        raise RuntimeError("draft-only release invariant violated")

    if args.dry_run:
        print(f"[dry-run] Target repo  : {args.target_repo}")
        print(f"[dry-run] Draft release: {payload['tag_name']} (draft={payload['draft']})")
        print(f"[dry-run] Title        : {payload['name']}")
        print(f"[dry-run] Body length  : {len(body)} chars (pure ASCII)")
        if readiness.get("artifacts"):
            assets_list = [readiness["artifacts"]["tarball"], readiness["artifacts"]["sha256_file"]]
            if readiness["artifacts"].get("manifest_file"):
                assets_list.append(readiness["artifacts"]["manifest_file"])
            print(f"[dry-run] Assets       : {', '.join(assets_list)}")
        return 0

    token = os.environ.get(args.token_env, "").strip()
    if not token and args.token_env == "CODEBERG_TOKEN":
        token = os.environ.get("FORGEJO_TOKEN", "").strip()
    if not token:
        print(f"ERROR: environment variable {args.token_env} is required", file=sys.stderr)
        return 2

    existing = _find_release_by_tag(args.target_repo, args.version, token)
    if existing is not None:
        if not existing.get("draft"):
            print(
                f"ERROR: release {args.version} is already published (not a draft); refusing to overwrite.",
                file=sys.stderr,
            )
            return 1
        rel_id = int(existing["id"])
        time.sleep(2.0)
        st, rel = _http_json(
            f"{FORGEJO_API}/repos/{args.target_repo}/releases/{rel_id}",
            token=token,
            method="PATCH",
            payload=payload,
        )
        if st not in (200, 201) or not isinstance(rel, dict):
            print(f"ERROR: failed to update Draft release #{rel_id}: HTTP {st}", file=sys.stderr)
            return 1
        print(f"UPDATED DRAFT RELEASE: id={rel_id} url={rel.get('html_url')}")
    else:
        time.sleep(2.0)
        st, rel = _http_json(
            f"{FORGEJO_API}/repos/{args.target_repo}/releases",
            token=token,
            method="POST",
            payload=payload,
        )
        if st not in (200, 201) or not isinstance(rel, dict):
            print(f"ERROR: failed to create Draft release: HTTP {st}", file=sys.stderr)
            return 1
        rel_id = int(rel["id"])
        print(f"CREATED DRAFT RELEASE: id={rel_id} url={rel.get('html_url')}")

    existing_assets = list(rel.get("assets") or [])
    art = readiness["artifacts"]
    upload_paths = [Path(art["tarball"]), Path(art["sha256_file"])]
    if art.get("manifest_file"):
        upload_paths.append(Path(art["manifest_file"]))
    for fpath in upload_paths:
        att = _upload_asset_replacing(args.target_repo, rel_id, existing_assets, fpath, token)
        print(f"UPLOADED DRAFT ASSET: {att['name']} ({att['size']} bytes)")

    print(
        f"DRAFT READY FOR MAINTAINER REVIEW: {rel.get('html_url')}\n"
        "Review notes and assets, then publish manually when ready."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
