#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for ci_change_filter.py, risk classification in upstream_watch.py,
check_release_ready.py, and create_draft_release.py."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_release_ready  # noqa: E402
import ci_change_filter  # noqa: E402
import create_draft_release  # noqa: E402
import upstream_watch  # noqa: E402


class TestCiChangeFilter(unittest.TestCase):
    def test_docs_only_paths_skip_cpp(self) -> None:
        res = ci_change_filter.classify_changed_files([
            "CHANGELOG.md",
            "README.md",
            "CONTRIBUTING.md",
            "CONTRIBUTORS.md",
            "docs/AUTOMATION.md",
            "examples/README.md",
            "LICENSE",
            "NOTICE",
            "LICENSES/MIT-exllamav3.txt",
            "LICENSES/MIT-ggml.txt",
            ".gitea/PULL_REQUEST_TEMPLATE.md",
        ])
        self.assertFalse(res["needs_cpp"])
        self.assertTrue(res["docs_only"])
        self.assertEqual(res["cpp_trigger_files"], [])

    def test_code_config_and_workflow_paths_require_cpp(self) -> None:
        for trigger in (
            "plugins/ktqi/ktqi.cpp",
            "CMakeLists.txt",
            "radiance-target.json",
            ".forgejo/workflows/ci.yml",
            "tools/ci_change_filter.py",
            "examples/qwen4-35b-a3b-tp2.yaml",
            "plugins/ktquant/recipes/qwen4-35b-a3b-ktq.recipe",
            "Dockerfile.build",
            "install.sh",
        ):
            res = ci_change_filter.classify_changed_files(["README.md", trigger])
            self.assertTrue(res["needs_cpp"], f"expected needs_cpp=True for {trigger}")
            self.assertFalse(res["docs_only"])
            self.assertEqual(res["cpp_trigger_files"], [trigger])

    def test_empty_and_zero_sha_are_failsafe_needs_cpp(self) -> None:
        res = ci_change_filter.classify_changed_files([])
        self.assertTrue(res["needs_cpp"])
        self.assertEqual(res["reason"], "empty_diff_failsafe")

        files, status = ci_change_filter.git_changed_files(REPO_ROOT, ci_change_filter.ZERO_SHA, "HEAD")
        self.assertIsNone(files)
        self.assertEqual(status, "missing_or_zero_base_ref")

    def test_cli_on_temp_git_repo_writes_github_output(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git binary not available")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "r"
            repo.mkdir()
            env = {
                "GIT_AUTHOR_NAME": "keptn42",
                "GIT_AUTHOR_EMAIL": "keptn42@noreply.invalid",
                "GIT_COMMITTER_NAME": "keptn42",
                "GIT_COMMITTER_EMAIL": "keptn42@noreply.invalid",
            }
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            (repo / "README.md").write_text("# hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], env=env, check=True)
            base_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            (repo / "CHANGELOG.md").write_text("# log\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "docs"], env=env, check=True)

            gh_out = Path(tmp) / "gh_out.txt"
            proc = subprocess.run(
                [
                    sys.executable, "-B", str(TOOLS_DIR / "ci_change_filter.py"),
                    "--repo", str(repo),
                    "--base", base_sha,
                    "--head", "HEAD",
                    "--github-output", str(gh_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            out_txt = gh_out.read_text(encoding="utf-8")
            self.assertIn("needs_cpp=false", out_txt)
            self.assertIn("docs_only=true", out_txt)


class TestRiskAndDraftReleaseTools(unittest.TestCase):
    def test_classify_risk_levels(self) -> None:
        low = upstream_watch.classify_risk({
            "old_abi": 50, "new_abi": 50, "abi_bumped": False,
            "abi_files": [], "arch_common_files": [], "arch_files": [],
            "libr4d_files": [], "vendored_hits": [], "removed_abi_rows": [],
            "new_config_flags": [],
        })
        self.assertEqual(low["level"], "low")

        med = upstream_watch.classify_risk({
            "old_abi": 50, "new_abi": 51, "abi_bumped": True,
            "abi_files": ["abi/rad_abi.h"], "arch_common_files": [], "arch_files": [],
            "libr4d_files": [], "vendored_hits": [], "removed_abi_rows": [],
            "new_config_flags": ["foo-flag"],
        })
        self.assertEqual(med["level"], "medium")

        high_vendored = upstream_watch.classify_risk({
            "old_abi": 50, "new_abi": 50, "abi_bumped": False,
            "abi_files": [], "arch_common_files": [], "arch_files": [],
            "libr4d_files": [],
            "vendored_hits": [{"local": "plugins/qwen4_ktq/rad_qsa.h", "upstream": "arch/qwen4exp_fp8/rad_qsa.h"}],
            "removed_abi_rows": [], "new_config_flags": [],
        })
        self.assertEqual(high_vendored["level"], "high")

        high_removed_abi = upstream_watch.classify_risk({
            "old_abi": 50, "new_abi": 51, "abi_bumped": True,
            "abi_files": ["abi/rad_abi_layout_rows.h"], "arch_common_files": [], "arch_files": [],
            "libr4d_files": [], "vendored_hits": [],
            "removed_abi_rows": ["ABI_FIELD(RadFoo, bar)"], "new_config_flags": [],
        })
        self.assertEqual(high_removed_abi["level"], "high")

    def test_check_release_ready_artifacts_and_risk_guardrail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tb = td / "radiance-ktq-ktq-2.9.0-r0.6.6-linux-x86_64-gfx1201.tar.gz"
            tb.write_bytes(b"synthetic tarball payload")
            digest = hashlib.sha256(tb.read_bytes()).hexdigest()
            sha_file = td / f"{tb.name}.sha256"
            sha_file.write_text(f"{digest}  {tb.name}\n", encoding="utf-8")

            gate = td / "GATE_REPORT.json"
            gate.write_text(json.dumps({
                "overall_pass": True,
                "verify_oot": "PASS",
                "isolated_builds": "PASS",
                "smoke_docker": "PASS",
                "radisa_status": "PASS",
                "sha256": digest,
            }), encoding="utf-8")

            ok, _, meta = check_release_ready.check_artifacts(tb, sha_file, gate, require_radisa=True)
            self.assertTrue(ok)
            self.assertEqual(meta["sha256"], digest)

            # Corrupt checksum must fail.
            sha_file.write_text("0" * 64 + f"  {tb.name}\n", encoding="utf-8")
            ok_bad, detail_bad, _ = check_release_ready.check_artifacts(tb, sha_file, gate, require_radisa=True)
            self.assertFalse(ok_bad)
            self.assertIn("SHA-256 mismatch", detail_bad)

        ok_l, _ = check_release_ready.check_risk_gate("low", allow_medium=False, allow_high=False)
        self.assertTrue(ok_l)
        ok_m_block, _ = check_release_ready.check_risk_gate("medium", allow_medium=False, allow_high=False)
        self.assertFalse(ok_m_block)
        ok_m_allow, _ = check_release_ready.check_risk_gate("medium", allow_medium=True, allow_high=False)
        self.assertTrue(ok_m_allow)
        ok_h_block, _ = check_release_ready.check_risk_gate("high", allow_medium=True, allow_high=False)
        self.assertFalse(ok_h_block)
        ok_h_allow, _ = check_release_ready.check_risk_gate("high", allow_medium=False, allow_high=True)
        self.assertTrue(ok_h_allow)

    def test_check_remote_ci_allows_skipped_path_filtered_jobs_on_green_commit(self) -> None:
        saved_http = check_release_ready._http_json
        try:
            check_release_ready._http_json = lambda _url, token="": (
                200,
                {
                    "state": "success",
                    "statuses": [
                        {"context": "CPU CI / Unit Tests", "status": "success"},
                        {"context": "CPU CI / Host Build (clang)", "status": "skipped"},
                        {"context": "CPU CI / Host Build (gcc)", "status": "skipped"},
                    ],
                },
            )
            ok, detail = check_release_ready.check_remote_ci("keptn42/radiance-ktq", "88e744bb18c0", "tok")
            self.assertTrue(ok, detail)
            self.assertIn("1 success, 2 skipped", detail)

            # All-skipped with zero success must still fail.
            check_release_ready._http_json = lambda _url, token="": (
                200,
                {
                    "state": "success",
                    "statuses": [{"context": "CPU CI / Host Build (clang)", "status": "skipped"}],
                },
            )
            ok_all_skip, detail_all_skip = check_release_ready.check_remote_ci("keptn42/radiance-ktq", "88e744bb18c0", "tok")
            self.assertFalse(ok_all_skip, detail_all_skip)

            # Any pending or failure status must fail even if combined state says success.
            check_release_ready._http_json = lambda _url, token="": (
                200,
                {
                    "state": "success",
                    "statuses": [
                        {"context": "CPU CI / Unit Tests", "status": "success"},
                        {"context": "CPU CI / Host Build (clang)", "status": "failure"},
                    ],
                },
            )
            ok_fail, detail_fail = check_release_ready.check_remote_ci("keptn42/radiance-ktq", "88e744bb18c0", "tok")
            self.assertFalse(ok_fail, detail_fail)
            self.assertIn("failure", detail_fail)
        finally:
            check_release_ready._http_json = saved_http

    def test_check_release_ready_and_create_draft_release_dry_run_cli(self) -> None:
        res_ready = subprocess.run(
            [
                sys.executable, "-B", str(TOOLS_DIR / "check_release_ready.py"),
                "--repo", str(REPO_ROOT),
                "--version", "ktq-2.9.0-r0.6.6",
                "--offline",
                "--skip-artifact-check",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_ready.returncode, 0, res_ready.stderr + res_ready.stdout)
        parsed = json.loads(res_ready.stdout)
        self.assertTrue(parsed["ready"])

        res_draft = subprocess.run(
            [
                sys.executable, "-B", str(TOOLS_DIR / "create_draft_release.py"),
                "--repo", str(REPO_ROOT),
                "--version", "ktq-2.9.0-r0.6.6",
                "--dry-run",
                "--offline",
                "--skip-artifact-check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_draft.returncode, 0, res_draft.stderr + res_draft.stdout)
        self.assertIn("draft=True", res_draft.stdout)

        # Guardrail: high risk must block without --allow-high-risk.
        res_block = subprocess.run(
            [
                sys.executable, "-B", str(TOOLS_DIR / "create_draft_release.py"),
                "--repo", str(REPO_ROOT),
                "--version", "ktq-2.9.0-r0.6.6",
                "--risk-level", "high",
                "--dry-run",
                "--offline",
                "--skip-artifact-check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_block.returncode, 1)

        # Guardrail: --offline without --dry-run must be rejected.
        res_live_offline = subprocess.run(
            [
                sys.executable, "-B", str(TOOLS_DIR / "create_draft_release.py"),
                "--repo", str(REPO_ROOT),
                "--version", "ktq-2.9.0-r0.6.6",
                "--offline",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_live_offline.returncode, 2)

    def test_build_release_body_expands_contributors_and_inserts_assets(self) -> None:
        body = create_draft_release.build_release_body(
            REPO_ROOT,
            "ktq-2.9.0-r0.6.6",
            target_repo="keptn42/radiance-ktq",
            artifact_meta={
                "tarball": "/tmp/radiance-ktq-ktq-2.9.0-r0.6.6-linux-x86_64-gfx1201.tar.gz",
                "size_bytes": 27935173,
                "sha256": "a" * 64,
            },
        )
        self.assertIn("https://git.radiance.stilldeadco.de/ktquant/radiance-ktq/src/branch/main/CONTRIBUTORS.md", body)
        self.assertIn("## Release Assets", body)
        self.assertIn("27,935,173", body)
        self.assertTrue(all(ord(c) < 128 for c in body))


if __name__ == "__main__":
    unittest.main()
