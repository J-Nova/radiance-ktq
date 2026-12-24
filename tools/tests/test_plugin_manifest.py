#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for generate_plugin_manifest.py and release manifest integration."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_release_ready  # noqa: E402
import generate_plugin_manifest  # noqa: E402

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


def _make_tarball(path: Path, pkg_name: str, rel_files: list[str]) -> Path:
    with tempfile.TemporaryDirectory() as stage:
        root = Path(stage) / pkg_name
        for rel in rel_files:
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(b"ELF-SYNTH-" + rel.encode("ascii"))
        with tarfile.open(path, "w:gz") as tf:
            tf.add(root, arcname=pkg_name)
    return path


class TestPluginManifest(unittest.TestCase):
    def test_generate_and_merge_manifest(self) -> None:
        rad_ver, rad_abi = generate_plugin_manifest.load_radiance_target(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            tb_gpu = _make_tarball(
                td / "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201.tar.gz",
                "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-gfx1201",
                EXPECTED_PLUGINS,
            )
            m1 = generate_plugin_manifest.build_manifest(
                repo=REPO_ROOT,
                version="ktq-2.9.0-r0.6.7",
                tarball_path=tb_gpu,
                arch_tag="linux-x86_64-gfx1201",
            )
            self.assertEqual(m1["schema_version"], 1)
            self.assertEqual(m1["channel"], "stable")
            self.assertEqual(m1["radiance_version"], rad_ver)
            self.assertEqual(m1["radiance_abi"], rad_abi)
            self.assertEqual(len(m1["assets"]), 1)
            a0 = m1["assets"][0]
            self.assertEqual(a0["os"], "linux")
            self.assertEqual(a0["arch"], "x86_64")
            self.assertEqual(a0["gpu_targets"], ["gfx1201", "gfx1200", "gfx12-generic"])
            self.assertEqual(a0["requires_core"], "stock")
            self.assertIn("ktqi", a0["provides"]["kernels"])
            self.assertIn("qwen4_ktq", a0["provides"]["architectures"])
            self.assertEqual(a0["provides"]["quantizers"], ["ktqquant"])

            # Merge a second host-only asset into the same release manifest.
            tb_host = _make_tarball(
                td / "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-host.tar.gz",
                "radiance-ktq-ktq-2.9.0-r0.6.7-linux-x86_64-host",
                ["quantizers/ktqquant.so", "architectures/qwen4_ktq.so"],
            )
            m2 = generate_plugin_manifest.build_manifest(
                repo=REPO_ROOT,
                version="ktq-2.9.0-r0.6.7",
                tarball_path=tb_host,
                arch_tag="linux-x86_64-host",
                existing_manifest=m1,
            )
            self.assertEqual(len(m2["assets"]), 2)
            self.assertEqual(
                [a["filename"] for a in m2["assets"]],
                sorted([tb_gpu.name, tb_host.name]),
            )

    def test_rejects_stock_plugin_in_tarball(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tb = _make_tarball(
                Path(tmp) / "bad.tar.gz",
                "bad",
                ["kernels/ktqi.so", "kernels/libr4d.so"],
            )
            with self.assertRaises(ValueError):
                generate_plugin_manifest.inspect_tarball_provides(tb)

    def test_package_release_emits_valid_manifest_and_release_gate_validates_it(self) -> None:
        rad_ver, rad_abi = generate_plugin_manifest.load_radiance_target(REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            home_in = Path(tmp) / "oot-home"
            out_dir = Path(tmp) / "release-out"
            for rel in EXPECTED_PLUGINS:
                p = home_in / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ELF-TEST-" + rel.encode("ascii"))

            res = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "package_release.sh"),
                    str(home_in),
                    "ktq-2.9.0-r0.6.7-test",
                    "linux-x86_64-gfx1201",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            manifest_path = out_dir / "plugin-manifest.json"
            self.assertTrue(manifest_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["radiance_version"], rad_ver)
            self.assertEqual(manifest["radiance_abi"], rad_abi)

            pkg = "radiance-ktq-ktq-2.9.0-r0.6.7-test-linux-x86_64-gfx1201"
            tarball = out_dir / f"{pkg}.tar.gz"
            sha_file = out_dir / f"{pkg}.tar.gz.sha256"

            ok, detail, meta = check_release_ready.check_artifacts(
                tarball,
                sha_file,
                None,
                repo=REPO_ROOT,
            )
            self.assertTrue(ok, detail)
            self.assertEqual(meta.get("manifest_file"), str(manifest_path))

            # Tampering with the manifest sha256 must fail check_artifacts.
            manifest["assets"][0]["sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            ok_bad, detail_bad, _ = check_release_ready.check_artifacts(
                tarball,
                sha_file,
                None,
                repo=REPO_ROOT,
            )
            self.assertFalse(ok_bad)
            self.assertIn("plugin manifest failed", detail_bad)

            # CLI --validate should pass on valid manifest and fail on bad sha256.
            rc_bad = generate_plugin_manifest.main([
                "--repo", str(REPO_ROOT),
                "--validate", str(manifest_path),
                "--tarball", str(tarball),
            ])
            self.assertEqual(rc_bad, 1)

            manifest["assets"][0]["sha256"] = hashlib.sha256(tarball.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            rc_ok = generate_plugin_manifest.main([
                "--repo", str(REPO_ROOT),
                "--validate", str(manifest_path),
                "--tarball", str(tarball),
            ])
            self.assertEqual(rc_ok, 0)

    def test_package_release_experimental_channel_and_core_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_in = Path(tmp) / "oot-home"
            out_dir = Path(tmp) / "release-exp"
            for rel in EXPECTED_PLUGINS:
                p = home_in / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ELF-EXP-" + rel.encode("ascii"))

            res = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "package_release.sh"),
                    str(home_in),
                    "ktq-2.9.0-r0.7.0-exp",
                    "linux-x86_64-gfx1201",
                    str(out_dir),
                    "--channel", "experimental",
                    "--requires-core", "hugypufy-pp2xtp2",
                    "--core-image", "docker.io/hugypufy/radiance:pp2xtp2-2.9.0-draft16",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            manifest = json.loads((out_dir / "plugin-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["channel"], "experimental")
            self.assertEqual(manifest["assets"][0]["requires_core"], "hugypufy-pp2xtp2")
            self.assertEqual(
                manifest["assets"][0]["core_image"],
                "docker.io/hugypufy/radiance:pp2xtp2-2.9.0-draft16",
            )


if __name__ == "__main__":
    unittest.main()
