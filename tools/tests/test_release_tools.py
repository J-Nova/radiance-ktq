#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for OOT release packaging tools."""

import hashlib
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
PACKAGE_RELEASE = TOOLS_DIR / "package_release.sh"

EXPECTED_PLUGINS = [
    "kernels/ktqi.so",
    "kernels/libr4d_hy4flash.so",
    "kernels/libr4d_ricursive.so",
    "kernels/libr4d_qwen4moe.so",
    "kernels/libr4d_qwen4_prefill.so",
    "kernels/libr4d_bailing.so",
    "kernels/libr4d_deepseek41.so",
    "kernels/libr4d_museglimmer.so",
    "kernels/libr4d_nemochonk.so",
    "kernels/libr4d_heph.so",
    "kernels/libr4d_gemma4.so",
    "quantizers/ktqquant.so",
    "architectures/qwen35_ktq.so",
    "architectures/qwen4_ktq.so",
    "architectures/gemma4_ktq.so",
    "architectures/bailing_ktq.so",
    "architectures/nemotronh_ktq.so",
    "architectures/nemotron35_embed_ktq.so",
    "architectures/nemotron35_decision_ktq.so",
    "architectures/hyv4flash.so",
    "architectures/ricursive_ktq.so",
    "architectures/deepseek41_ktq.so",
    "architectures/museglimmer_ktq.so",
    "architectures/nemochonk_ktq.so",
]


class TestReleaseTools(unittest.TestCase):
    def test_package_release_creates_verified_tarball_and_excludes_stock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_in = Path(tmp) / "oot-home"
            out_dir = Path(tmp) / "release-out"
            for rel in EXPECTED_PLUGINS:
                p = home_in / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ELF-TEST-" + rel.encode("ascii"))

            # Stock plugins placed beside OOT plugins must never be bundled.
            for stock in ("kernels/libr4d.so", "kernels/libref.so", "quantizers/libquant.so"):
                sp = home_in / stock
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_bytes(b"STOCK-DO-NOT-BUNDLE")

            res = subprocess.run(
                [
                    "bash",
                    str(PACKAGE_RELEASE),
                    str(home_in),
                    "ktq-2.6.0-r0.6.0-test",
                    "linux-x86_64-gfx1201",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            pkg = "radiance-ktq-ktq-2.6.0-r0.6.0-test-linux-x86_64-gfx1201"
            tarball = out_dir / f"{pkg}.tar.gz"
            sha_file = out_dir / f"{pkg}.tar.gz.sha256"
            self.assertTrue(tarball.is_file())
            self.assertTrue(sha_file.is_file())

            actual_sha = hashlib.sha256(tarball.read_bytes()).hexdigest()
            sha_line = sha_file.read_text(encoding="utf-8").strip()
            self.assertEqual(sha_line, f"{actual_sha}  {pkg}.tar.gz")

            with tarfile.open(tarball, "r:gz") as tf:
                names = set(tf.getnames())
            for rel in EXPECTED_PLUGINS:
                self.assertIn(f"{pkg}/{rel}", names)
            for doc in ("README.md", "CHANGELOG.md", "CONTRIBUTORS.md", "LICENSE", "NOTICE"):
                self.assertIn(f"{pkg}/{doc}", names)
            for stock in ("kernels/libr4d.so", "kernels/libref.so", "quantizers/libquant.so"):
                self.assertNotIn(f"{pkg}/{stock}", names)

    def test_package_release_fails_fast_when_plugin_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_in = Path(tmp) / "oot-home"
            out_dir = Path(tmp) / "release-out"
            for rel in EXPECTED_PLUGINS[:-1]:
                p = home_in / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ELF-TEST")

            res = subprocess.run(
                [
                    "bash",
                    str(PACKAGE_RELEASE),
                    str(home_in),
                    "ktq-2.6.0-r0.6.0-test",
                    "linux-x86_64-gfx1201",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("required OOT plugin missing", res.stderr)

    def test_package_release_rejects_missing_option_values(self) -> None:
        for flag in ("--channel", "--requires-core", "--core-image"):
            res = subprocess.run(
                [
                    "bash",
                    str(PACKAGE_RELEASE),
                    "/tmp/nonexistent-home",
                    "ktq-2.11.0-r0.7.0-test",
                    "linux-x86_64-gfx1201",
                    "/tmp/nonexistent-out",
                    flag,
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2, (flag, res.stderr))
            self.assertIn(f"{flag} requires a value", res.stderr)


if __name__ == "__main__":
    unittest.main()
