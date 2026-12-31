#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for OOT plugin list consistency and audit filename safety."""

import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
VERIFY_OOT = TOOLS_DIR / "verify_oot.sh"
SMOKE_DOCKER = TOOLS_DIR / "smoke_docker_oot.sh"
PACKAGE_RELEASE = TOOLS_DIR / "package_release.sh"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import chain_scalar_audit_oot  # noqa: E402

PLUGIN_PATH_RE = re.compile(r"^(kernels|quantizers|architectures)/[A-Za-z0-9_.-]+\.so$")


def _parse_for_rel_blocks(text: str) -> list[list[str]]:
    lines = text.splitlines()
    blocks: list[list[str]] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].split("#", 1)[0].strip()
        if stripped.startswith("for rel in"):
            items: list[str] = []
            while idx < len(lines):
                line = lines[idx]
                part = line.split("#", 1)[0].strip()
                if part:
                    for tok in shlex.split(part.replace("\\", " ")):
                        tok = tok.rstrip(";")
                        if PLUGIN_PATH_RE.match(tok):
                            items.append(tok)
                if "; do" in line or part == "do":
                    break
                idx += 1
            blocks.append(items)
        idx += 1
    return blocks


def _parse_smoke_plugins(text: str) -> list[str]:
    m = re.search(r"OOT_PLUGINS=\(\s*(.*?)\s*\)", text, re.DOTALL)
    if not m:
        raise AssertionError("OOT_PLUGINS array not found in smoke_docker_oot.sh")
    items: list[str] = []
    for tok in shlex.split(m.group(1)):
        if PLUGIN_PATH_RE.match(tok):
            items.append(tok)
    return items


class TestOotPluginLists(unittest.TestCase):
    def test_plugin_lists_match_across_tools(self) -> None:
        verify_text = VERIFY_OOT.read_text(encoding="utf-8")
        smoke_text = SMOKE_DOCKER.read_text(encoding="utf-8")
        package_text = PACKAGE_RELEASE.read_text(encoding="utf-8")

        verify_blocks = _parse_for_rel_blocks(verify_text)
        self.assertEqual(len(verify_blocks), 3, "Expected 3 'for rel in' blocks in verify_oot.sh")
        verify_base, verify_hip_expect, verify_hip_fallback = verify_blocks

        self.assertEqual(
            verify_hip_expect,
            verify_hip_fallback,
            "HIP plugin loops in verify_oot.sh must stay aligned",
        )
        verify_all = verify_base + verify_hip_expect
        smoke_all = _parse_smoke_plugins(smoke_text)
        package_blocks = _parse_for_rel_blocks(package_text)
        self.assertEqual(len(package_blocks), 1, "Expected 1 'for rel in' block in package_release.sh")
        package_all = package_blocks[0]

        self.assertGreater(len(verify_all), 0)
        self.assertEqual(len(verify_all), len(set(verify_all)), "Duplicate plugin in verify_oot.sh")
        self.assertEqual(len(smoke_all), len(set(smoke_all)), "Duplicate plugin in smoke_docker_oot.sh")
        self.assertEqual(len(package_all), len(set(package_all)), "Duplicate plugin in package_release.sh")

        self.assertEqual(set(verify_all), set(smoke_all))
        self.assertEqual(set(verify_all), set(package_all))

    def test_smoke_docker_uses_dynamic_plugin_count(self) -> None:
        smoke_text = SMOKE_DOCKER.read_text(encoding="utf-8")
        self.assertIn("${#OOT_PLUGINS[@]} OOT plugins active", smoke_text)
        self.assertNotRegex(smoke_text, r"\b\d+\s+OOT plugins active")

    def test_smoke_docker_dry_run_reports_plugin_count(self) -> None:
        smoke_all = _parse_smoke_plugins(SMOKE_DOCKER.read_text(encoding="utf-8"))
        res = subprocess.run(
            ["bash", str(SMOKE_DOCKER), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"Required OOT plugins ({len(smoke_all)}):", res.stdout)

    def test_chain_scalar_audit_prefixes_plugin_dir(self) -> None:
        hy4_s = chain_scalar_audit_oot.unit_asm_name(
            "/src/plugins/libr4d_hy4flash/r4d_rows.hip"
        )
        ric_s = chain_scalar_audit_oot.unit_asm_name(
            "/src/plugins/libr4d_ricursive/r4d_rows.hip"
        )
        self.assertNotEqual(hy4_s, ric_s)
        self.assertEqual(hy4_s, "libr4d_hy4flash_r4d_rows.hip.s")
        self.assertEqual(ric_s, "libr4d_ricursive_r4d_rows.hip.s")

    def test_chain_scalar_audit_deduplicates_and_excludes_tests(self) -> None:
        cc = [
            {"file": "/src/plugins/ktqi/embed_ktqi.hip", "command": "clang++ -O3 embed_ktqi.hip"},
            {"file": "/src/plugins/ktqi/embed_ktqi.hip", "command": "clang++ -O3 -fPIC embed_ktqi.hip"},
            {"file": "/src/plugins/ktqi/tests/test_moe.hip", "command": "clang++ -O3 test_moe.hip"},
            {"file": "/src/plugins/libr4d_ricursive/tests/gpu_test.hip", "command": "clang++ -O3 gpu_test.hip"},
            {"file": "/src/plugins/libr4d_ricursive/r4d_rows.hip", "command": "clang++ -O3 -fPIC r4d_rows.hip"},
        ]
        units = chain_scalar_audit_oot.select_audit_units(cc)
        self.assertEqual(
            sorted(u["file"] for u in units),
            ["/src/plugins/ktqi/embed_ktqi.hip", "/src/plugins/libr4d_ricursive/r4d_rows.hip"],
        )
        self.assertIn("-fPIC", units[0]["command"])

    def test_pair_chain_tus_covered_by_chain_scalar_audit(self) -> None:
        # All 3 ktqi_dense_pair TUs must be selected by chain_scalar_audit_oot.
        cc = [
            {"file": f"/src/plugins/ktqi/ktqi_nt_cub_pair_{name}.hip",
             "command": "clang++ -O3 -fPIC ktqi_nt_cub_pair.hip"}
            for name in ("same", "mix0", "mix1")
        ]
        units = chain_scalar_audit_oot.select_audit_units(cc)
        self.assertEqual(
            sorted(u["file"] for u in units),
            sorted(c["file"] for c in cc),
            "pair TUs must all be chain_scalar_audit units",
        )
        cmake = (REPO_ROOT / "plugins" / "ktqi" / "CMakeLists.txt").read_text(encoding="utf-8")
        for name in ("same", "mix0", "mix1"):
            self.assertIn(f"ktqi_nt_cub_pair_{name}.hip", cmake)

    def test_every_rad_add_plugin_has_binary_ident_wiring(self) -> None:
        root_cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        m = re.search(
            r"foreach\(_ktq_plugin\s+IN\s+ITEMS\s+(.*?)\)\s*if\(TARGET\s+\$\{_ktq_plugin\}\)\s*ktq_add_binary_ident\(\$\{_ktq_plugin\}\)",
            root_cmake,
            re.DOTALL,
        )
        self.assertIsNotNone(m, "ktq_add_binary_ident loop not found in root CMakeLists.txt")
        root_ident_targets = set(m.group(1).split())

        declared_plugins: set[str] = set()
        for cmake_file in sorted((REPO_ROOT / "plugins").glob("*/CMakeLists.txt")):
            text = cmake_file.read_text(encoding="utf-8")
            targets = re.findall(r"^\s*rad_add_plugin\(\s*([A-Za-z0-9_]+)\b", text, re.MULTILINE)
            declared_plugins.update(targets)
            if cmake_file.parent.name.startswith("libr4d_"):
                for tgt in targets:
                    self.assertIn(
                        f"ktq_add_binary_ident({tgt})",
                        text,
                        f"standalone {cmake_file.relative_to(REPO_ROOT)} must call ktq_add_binary_ident({tgt})",
                    )

        self.assertGreater(len(declared_plugins), 0)
        self.assertEqual(
            declared_plugins,
            root_ident_targets,
            "Root CMakeLists.txt ktq_add_binary_ident list must match every rad_add_plugin() target",
        )

    def test_spill_audit_and_isolated_lists_match_across_scripts_and_ci(self) -> None:
        verify_text = VERIFY_OOT.read_text(encoding="utf-8")
        gpu_gate_text = (TOOLS_DIR / "gpu_gate_oot.sh").read_text(encoding="utf-8")
        ci_text = (REPO_ROOT / ".forgejo" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        m_v_spill = re.search(r"for extra_so in\s*(.*?);\s*do", verify_text, re.DOTALL)
        self.assertIsNotNone(m_v_spill, "STRICT_SO loop not found in verify_oot.sh")
        verify_spill = sorted(re.findall(r"/kernels/([A-Za-z0-9_.-]+\.so)", m_v_spill.group(1)))

        m_g_spill = re.search(r"STRICT_SPILL_PLUGINS=\(\s*(.*?)\s*\)", gpu_gate_text, re.DOTALL)
        self.assertIsNotNone(m_g_spill, "STRICT_SPILL_PLUGINS array not found in gpu_gate_oot.sh")
        gpu_spill = sorted(re.findall(r"([A-Za-z0-9_.-]+\.so)", m_g_spill.group(1)))
        self.assertEqual(verify_spill, gpu_spill, "gpu_gate_oot.sh and verify_oot.sh spill lists drifted")

        m_v_iso = re.search(r"for p in ([^\n;]+); do", verify_text)
        m_c_iso = re.search(r"for p in ([^\n;]+); do", ci_text)
        self.assertIsNotNone(m_v_iso, "Isolated build loop not found in verify_oot.sh")
        self.assertIsNotNone(m_c_iso, "Isolated build loop not found in ci.yml")
        self.assertEqual(
            m_v_iso.group(1).split(),
            m_c_iso.group(1).split(),
            "verify_oot.sh and ci.yml isolated plugin build matrices drifted",
        )


if __name__ == "__main__":
    unittest.main()
