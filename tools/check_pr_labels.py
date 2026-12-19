#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Verify that a Forgejo or GitHub pull request carries a type label.

Reads the Actions event JSON payload (from --event, FORGEJO_EVENT_PATH, or
GITHUB_EVENT_PATH) and checks that pull_request.labels contains at least one
repository type label: bug, feature, perf, docs, or packaging.

When --live-fallback is enabled and the event snapshot has no required type
label, the script re-queries the live Forgejo/GitHub issue labels API so newly
opened or rapidly relabeled pull requests do not fail on a stale webhook
snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REQUIRED_TYPE_LABELS: tuple[str, ...] = (
    "bug",
    "feature",
    "perf",
    "docs",
    "packaging",
)


def _normalize_label_list(raw_labels: object) -> list[str]:
    if raw_labels is None:
        return []
    if not isinstance(raw_labels, list):
        raise ValueError("labels field must be a list")
    names: list[str] = []
    for item in raw_labels:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
        elif isinstance(item, str):
            names.append(item)
    return sorted(set(names))


def extract_pr_labels(event: dict) -> list[str]:
    """Return sorted label names from a pull_request event payload."""
    pr = event.get("pull_request")
    if not isinstance(pr, dict):
        raise ValueError("event payload does not contain a 'pull_request' object")
    raw_labels = pr.get("labels")
    if raw_labels is not None and not isinstance(raw_labels, list):
        raise ValueError("pull_request.labels must be a list")
    return _normalize_label_list(raw_labels)


def resolve_live_labels_url(event: dict) -> str | None:
    """Resolve the Forgejo/GitHub REST API URL for live PR labels, or None."""
    pr = event.get("pull_request")
    if not isinstance(pr, dict):
        return None
    pr_num = pr.get("number") or event.get("number")
    if not isinstance(pr_num, int) or isinstance(pr_num, bool) or pr_num <= 0:
        return None

    repo_slug = ""
    repo_obj = event.get("repository")
    if isinstance(repo_obj, dict) and isinstance(repo_obj.get("full_name"), str):
        repo_slug = repo_obj["full_name"].strip()
    if not repo_slug:
        repo_slug = os.environ.get("GITHUB_REPOSITORY", "").strip()

    api_base = (
        os.environ.get("FORGEJO_API_URL", "").strip()
        or os.environ.get("GITHUB_API_URL", "").strip()
    )
    if api_base and repo_slug:
        return f"{api_base.rstrip('/')}/repos/{repo_slug}/issues/{pr_num}/labels"

    pr_url = pr.get("url")
    if isinstance(pr_url, str) and pr_url.startswith(("http://", "https://")):
        return pr_url
    return None


def fetch_live_pr_labels(url: str, *, token: str = "", timeout: float = 15.0) -> list[str]:
    """Fetch current label names from a Forgejo/GitHub labels or PR endpoint."""
    headers = {"User-Agent": "radiance-ktq-pr-labels"}
    if token:
        headers["Authorization"] = f"token {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
    payload = json.loads(raw) if raw else []
    if isinstance(payload, list):
        return _normalize_label_list(payload)
    if isinstance(payload, dict) and "labels" in payload:
        return _normalize_label_list(payload.get("labels"))
    raise ValueError("unexpected live API response shape for PR labels")


def check_labels(labels: list[str]) -> tuple[bool, str]:
    """Return (ok, message) after verifying at least one required type label is present."""
    matched = [lbl for lbl in labels if lbl in REQUIRED_TYPE_LABELS]
    if matched:
        return (
            True,
            f"PR labels OK: found type label(s) {', '.join(matched)} "
            f"(all labels: {', '.join(labels)}).",
        )
    allowed = ", ".join(REQUIRED_TYPE_LABELS)
    current = ", ".join(labels) if labels else "(none)"
    return (
        False,
        f"PR is missing a required type label. Current labels: {current}. "
        f"Add at least one of [{allowed}] (plus matching area:* label(s) if applicable). "
        "External contributors without label permission can wait for a maintainer to add "
        "the label; this check re-runs automatically once labeled.",
    )


def resolve_event_path(cli_path: str | None) -> Path | None:
    if cli_path:
        return Path(cli_path)
    for env_key in ("FORGEJO_EVENT_PATH", "GITHUB_EVENT_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return Path(val)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify that a pull request has at least one required type label."
    )
    parser.add_argument(
        "--event",
        help="Path to the Forgejo/GitHub Actions event JSON file "
        "(defaults to $FORGEJO_EVENT_PATH or $GITHUB_EVENT_PATH).",
    )
    parser.add_argument(
        "--live-fallback",
        action="store_true",
        help="Re-query the live Forgejo/GitHub PR API when the event snapshot lacks a type label.",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=2.0,
        help="Wait seconds before the live API fallback on opened/reopened events (default: 2.0).",
    )
    args = parser.parse_args(argv)

    event_path = resolve_event_path(args.event)
    if event_path is None:
        print(
            "ERROR: no event file specified (pass --event or set "
            "FORGEJO_EVENT_PATH / GITHUB_EVENT_PATH).",
            file=sys.stderr,
        )
        return 2
    if not event_path.is_file():
        print(f"ERROR: event file does not exist: {event_path}", file=sys.stderr)
        return 2

    try:
        event = json.loads(event_path.read_text(encoding="utf-8"))
        labels = extract_pr_labels(event)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: failed to read PR labels from {event_path}: {exc}", file=sys.stderr)
        return 2

    ok, msg = check_labels(labels)
    if not ok and args.live_fallback:
        live_url = resolve_live_labels_url(event)
        if live_url:
            action = str(event.get("action") or "").strip().lower()
            if action in ("opened", "reopened") and args.settle_seconds > 0:
                time.sleep(args.settle_seconds)
            token = (
                os.environ.get("FORGEJO_TOKEN", "").strip()
                or os.environ.get("GITHUB_TOKEN", "").strip()
            )
            try:
                live_labels = fetch_live_pr_labels(live_url, token=token)
                ok, msg = check_labels(live_labels)
            except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
                print(
                    f"NOTE: live PR label fallback failed ({exc}); using event payload.",
                    file=sys.stderr,
                )

    stream = sys.stdout if ok else sys.stderr
    print(msg, file=stream)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
