#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""check_pr_labels.py -- Verify that a Forgejo/GitHub pull request carries a type label.

Reads the Forgejo/GitHub Actions event JSON payload (from --event, FORGEJO_EVENT_PATH,
or GITHUB_EVENT_PATH) and checks that pull_request.labels contains at least one
repository type label: bug, feature, perf, docs, or packaging.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REQUIRED_TYPE_LABELS: tuple[str, ...] = (
    "bug",
    "feature",
    "perf",
    "docs",
    "packaging",
)


def extract_pr_labels(event: dict) -> list[str]:
    """Return sorted label names from a pull_request event payload."""
    pr = event.get("pull_request")
    if not isinstance(pr, dict):
        raise ValueError("event payload does not contain a 'pull_request' object")
    raw_labels = pr.get("labels")
    if raw_labels is None:
        return []
    if not isinstance(raw_labels, list):
        raise ValueError("pull_request.labels must be a list")
    names: list[str] = []
    for item in raw_labels:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
        elif isinstance(item, str):
            names.append(item)
    return sorted(set(names))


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
    stream = sys.stdout if ok else sys.stderr
    print(msg, file=stream)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
