#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for radiance-target.json sync, bump_radiance_version.py,
upstream_watch.py impact reports, and auto_release_gate.sh."""

from __future__ import annotations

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

import bump_radiance_version  # noqa: E402
import upstream_watch  # noqa: E402


class TestUpstreamAutomation(unittest.TestCase):
    def test_repo_target_sync_check_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(TOOLS_DIR / "bump_radiance_version.py"), "--repo", str(REPO_ROOT), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("RADIANCE TARGET SYNC OK:", res.stdout)

    def test_bump_radiance_version_roundtrip_on_temp_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "repo"
            dst.mkdir()
            target = bump_radiance_version.load_target(REPO_ROOT)
            files_to_copy = ["radiance-target.json"] + [
                rel for rel, _ in bump_radiance_version._file_rules(
                    str(target["radiance_version"]), int(target["radiance_abi"])
                )
            ]
            for rel in files_to_copy:
                src = REPO_ROOT / rel
                if src.is_file():
                    out = dst / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, out)

            # Dry-run bump to synthetic future version reports changes without modifying files.
            dr = bump_radiance_version.apply_bump(dst, "99.0.0", 999, dry_run=True)
            self.assertIn("radiance-target.json", dr)
            self.assertIn("CMakeLists.txt", dr)
            self.assertIn(".forgejo/workflows/ci.yml", dr)
            self.assertEqual(bump_radiance_version.load_target(dst)["radiance_abi"], int(target["radiance_abi"]))

            # Live bump updates all files and --check passes on the bumped repo.
            changed = bump_radiance_version.apply_bump(dst, "99.0.0", 999, dry_run=False)
            self.assertGreaterEqual(len(changed), 15)
            self.assertEqual(bump_radiance_version.load_target(dst)["radiance_version"], "99.0.0")
            self.assertEqual(bump_radiance_version.load_target(dst)["radiance_abi"], 999)
            self.assertEqual(bump_radiance_version.apply_bump(dst, "99.0.0", 999, check_only=True), [])

            cmake_txt = (dst / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn("find_package(radiance 999 REQUIRED)", cmake_txt)
            self.assertIn("ktq_require_abi(999)", cmake_txt)
            ci_txt = (dst / ".forgejo/workflows/ci.yml").read_text(encoding="utf-8")
            self.assertIn("--branch v99.0.0", ci_txt)
            self.assertIn("Radiance v99.0.0 ABI 999", ci_txt)
            pr_tpl = (dst / ".gitea/PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
            self.assertIn("stilldeadcode/radiance:99.0.0", pr_tpl)
            bug_tpl = (dst / ".gitea/ISSUE_TEMPLATE/bug_report.md").read_text(encoding="utf-8")
            self.assertIn("`v99.0.0`, ABI 999", bug_tpl)
            gate_sh = (dst / "tools/auto_release_gate.sh").read_text(encoding="utf-8")
            self.assertIn('|| echo "99.0.0"', gate_sh)

    def test_upstream_watch_report_detects_abi_vendored_and_config_changes(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git binary not available")
        with tempfile.TemporaryDirectory() as tmp:
            up = Path(tmp) / "upstream"
            up.mkdir()
            env = {
                "GIT_AUTHOR_NAME": "Deadcode",
                "GIT_AUTHOR_EMAIL": "dev@example.invalid",
                "GIT_COMMITTER_NAME": "Deadcode",
                "GIT_COMMITTER_EMAIL": "dev@example.invalid",
                "GIT_AUTHOR_DATE": "2026-12-09T12:00:00Z",
                "GIT_COMMITTER_DATE": "2026-12-09T12:00:00Z",
            }
            subprocess.run(["git", "-C", str(up), "init", "-q"], check=True)

            def write_rel(rel: str, content: str) -> None:
                p = up / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            target = bump_radiance_version.load_target(REPO_ROOT)
            cur_ver = str(target["radiance_version"])
            cur_abi = int(target["radiance_abi"])
            next_ver = "99.0.0"
            next_abi = cur_abi + 1
            cur_tag = f"v{cur_ver}"
            next_tag = f"v{next_ver}"

            write_rel("abi/rad_abi.h", f"#define RAD_ABI_VERSION {cur_abi}u\n")
            write_rel("abi/rad_abi_layout_rows.h", "ABI_FIELD(RadGeneratorDecl, drop_prefix_edit)\n")
            write_rel("arch/qwen4exp_fp8/rad_qsa.h", f"// {cur_tag}\n")
            write_rel("core/config.cpp", 'flag("--tp");\n')
            subprocess.run(["git", "-C", str(up), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(up), "commit", "-q", "-m", f"Radiance {cur_ver}"], env=env, check=True)
            subprocess.run(["git", "-C", str(up), "tag", cur_tag], check=True)

            write_rel("abi/rad_abi.h", f"#define RAD_ABI_VERSION {next_abi}u\n")
            write_rel(
                "abi/rad_abi_layout_rows.h",
                "ABI_FIELD(RadGeneratorDecl, drop_prefix_edit)\n"
                "ABI_FIELD(RadGeneratorDecl, rope_scheme)\n",
            )
            write_rel("arch/qwen4exp_fp8/rad_qsa.h", f"// {next_tag} fix\n")
            write_rel("core/config.cpp", 'flag("--tp");\nflag("--synthetic-future-flag");\n')
            subprocess.run(["git", "-C", str(up), "add", "-A"], check=True)
            subprocess.run(["git", "-C", str(up), "commit", "-q", "-m", f"Radiance {next_ver}"], env=env, check=True)
            subprocess.run(["git", "-C", str(up), "tag", next_tag], check=True)

            analysis = upstream_watch.analyze_upstream_diff(
                up, cur_tag, next_tag, list(target.get("vendored_headers") or [])
            )
            self.assertEqual(analysis["old_abi"], cur_abi)
            self.assertEqual(analysis["new_abi"], next_abi)
            self.assertTrue(analysis["abi_bumped"])
            self.assertEqual(len(analysis["added_abi_rows"]), 1)
            self.assertEqual(len(analysis["vendored_hits"]), 1)
            self.assertIn("synthetic-future-flag", analysis["new_config_flags"])

            md = upstream_watch.render_impact_report(analysis, target_version=next_ver, docker_image_ready=False)
            self.assertIn(f"ABI `{cur_abi}` -> **`{next_abi}`**", md)
            self.assertIn("plugins/qwen4_ktq/rad_qsa.h", md)
            self.assertIn("`synthetic-future-flag`", md)
            self.assertIn("not yet published", md)
            self.assertTrue(all(ord(c) < 128 for c in md))

            # Exercise CLI dry-run sync end-to-end.
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(TOOLS_DIR / "upstream_watch.py"),
                    "sync",
                    "--repo",
                    str(REPO_ROOT),
                    "--upstream-dir",
                    str(up),
                    "--target-version",
                    next_ver,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn(f"Port radiance-ktq to Radiance {next_tag} (ABI {next_abi})", res.stdout)
            self.assertIn(f"feat/radiance-{next_ver}-port", res.stdout)

    def test_auto_release_gate_dry_run_and_syntax(self) -> None:
        script = TOOLS_DIR / "auto_release_gate.sh"
        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        res = subprocess.run(
            [
                "bash",
                str(script),
                "--dry-run",
                "--version",
                "ktq-2.9.0-r0.6.6",
                "--radiance-ver",
                "2.9.0",
                "--jobs",
                "16",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("stilldeadcode/radiance:2.9.0", res.stdout)
        self.assertIn("tools/verify_oot.sh", res.stdout)
        self.assertIn("tools/package_release.sh", res.stdout)
        self.assertIn("[unlocked, parallel]", res.stdout)
        self.assertIn("never tags or publishes", res.stdout)


if __name__ == "__main__":
    unittest.main()
