#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Unit tests for tools/check_pr_labels.py."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_pr_labels as cpl  # noqa: E402


class TestCheckPrLabels(unittest.TestCase):
    def _run_with_event(self, payload: dict) -> tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "event.json"
            ev.write_text(json.dumps(payload), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = cpl.main(["--event", str(ev)])
            return rc, out.getvalue(), err.getvalue()

    def test_passes_for_every_required_type_label(self) -> None:
        for lbl in cpl.REQUIRED_TYPE_LABELS:
            rc, out, err = self._run_with_event(
                {"pull_request": {"labels": [{"name": lbl}, {"name": "area:ktqi"}]}}
            )
            self.assertEqual(rc, 0, msg=f"expected pass for {lbl}, stderr={err}")
            self.assertIn(lbl, out)
            self.assertEqual(err, "")

    def test_fails_when_no_labels(self) -> None:
        rc, out, err = self._run_with_event({"pull_request": {"labels": []}})
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("missing a required type label", err)
        self.assertIn("(none)", err)

    def test_fails_when_only_area_or_status_labels(self) -> None:
        rc, out, err = self._run_with_event(
            {"pull_request": {"labels": [{"name": "area:qwen4"}, {"name": "needs-hardware-test"}]}}
        )
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("area:qwen4", err)
        self.assertIn("bug, feature, perf, docs, packaging", err)

    def test_handles_null_labels_field(self) -> None:
        rc, _, err = self._run_with_event({"pull_request": {"labels": None}})
        self.assertEqual(rc, 1)
        self.assertIn("(none)", err)

    def test_reads_github_event_path_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev = Path(tmp) / "event.json"
            ev.write_text(
                json.dumps({"pull_request": {"labels": [{"name": "docs"}]}}),
                encoding="utf-8",
            )
            old_fg = os.environ.pop("FORGEJO_EVENT_PATH", None)
            old_gh = os.environ.get("GITHUB_EVENT_PATH")
            os.environ["GITHUB_EVENT_PATH"] = str(ev)
            try:
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cpl.main([])
                self.assertEqual(rc, 0)
                self.assertIn("docs", out.getvalue())
            finally:
                if old_fg is not None:
                    os.environ["FORGEJO_EVENT_PATH"] = old_fg
                if old_gh is None:
                    os.environ.pop("GITHUB_EVENT_PATH", None)
                else:
                    os.environ["GITHUB_EVENT_PATH"] = old_gh

    def test_returns_2_on_missing_pull_request_key(self) -> None:
        rc, _, err = self._run_with_event({"action": "push"})
        self.assertEqual(rc, 2)
        self.assertIn("pull_request", err)

    def test_returns_2_on_missing_file(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cpl.main(["--event", "/nonexistent/path/event.json"])
        self.assertEqual(rc, 2)
        self.assertIn("does not exist", err.getvalue())


if __name__ == "__main__":
    unittest.main()
