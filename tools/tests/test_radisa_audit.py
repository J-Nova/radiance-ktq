#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for tools/radisa_audit_oot.py (ELF extraction, dedup, parallel exec, cache)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
SCRIPT = TOOLS_DIR / "radisa_audit_oot.py"


def _make_fake_amdgpu_elf(payload: bytes) -> bytes:
    """Build a minimal valid header slice recognized by spill_audit_oot.extract_amdgpu_elfs()."""
    body_len = max(64, len(payload))
    e_shoff = 64 + body_len
    e_shentsize = 64
    e_shnum = 1
    hdr = bytearray(64)
    hdr[0:4] = b"\x7fELF"
    hdr[4] = 2  # ELFCLASS64
    hdr[5] = 1  # ELFDATA2LSB
    hdr[18:20] = (224).to_bytes(2, "little")  # EM_AMDGPU
    hdr[40:48] = e_shoff.to_bytes(8, "little")
    hdr[58:60] = e_shentsize.to_bytes(2, "little")
    hdr[60:62] = e_shnum.to_bytes(2, "little")
    body = payload.ljust(body_len, b"\x00")
    shdr = b"\x00" * (e_shentsize * e_shnum)
    return bytes(hdr) + body + shdr


def _install_fake_radisa(root: Path, *, mode: str = "pass", marker: str = "v1") -> Path:
    pkg = root / "radisa"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(f"VERSION = {marker!r}\n", encoding="utf-8")
    (pkg / "check.py").write_text(
        f"# marker={marker}\nMODE = {mode!r}\n",
        encoding="utf-8",
    )
    (pkg / "__main__.py").write_text(
        f"""
import json, pathlib, sys
mode = {mode!r}
args = sys.argv[1:]
assert args and args[0] == "check", args
target = pathlib.Path(args[1])
strict = "--strict" in args
raw = target.read_bytes()
inv_log = pathlib.Path({str(root / "invocations.log")!r})
with inv_log.open("a", encoding="utf-8") as fh:
    fh.write(target.name + "\\n")

if mode == "fail" and b"FAIL_KERNEL" in raw:
    rep = {{
        "schema": "radisa-check-v1",
        "status": "FAIL",
        "exit_code": 1,
        "counts": {{"error": 1}},
        "operand_model": {{"known": 10, "unknown": 0}},
        "findings": [],
        "kernels": [{{
            "name": "bad_kern",
            "instructions": 10,
            "findings": [{{
                "rule": "MISSING_WAITCNT",
                "severity": "error",
                "pc": "0x20",
                "message": "missing wait before read",
            }}],
        }}],
    }}
    print(json.dumps(rep))
    sys.exit(1)

if mode == "warn" and b"WARN_KERNEL" in raw:
    status = "FAIL" if strict else "PASS"
    rc = 1 if strict else 0
    rep = {{
        "schema": "radisa-check-v1",
        "status": status,
        "exit_code": rc,
        "counts": {{"warning": 1}},
        "operand_model": {{"known": 12, "unknown": 0}},
        "findings": [],
        "kernels": [{{
            "name": "warn_kern",
            "instructions": 12,
            "findings": [{{
                "rule": "LDS_BARRIER_REVIEW",
                "severity": "warning",
                "pc": "0x40",
                "message": "warning finding",
            }}],
        }}],
    }}
    print(json.dumps(rep))
    sys.exit(rc)

rep = {{
    "schema": "radisa-check-v1",
    "status": "PASS",
    "exit_code": 0,
    "counts": {{}},
    "operand_model": {{"known": 42, "unknown": 0}},
    "findings": [],
    "kernels": [
        {{"name": "k_main", "instructions": 30, "findings": []}},
        {{"name": "f_helper", "kind": "function", "instructions": 12, "findings": []}},
    ],
}}
print(json.dumps(rep))
sys.exit(0)
""",
        encoding="utf-8",
    )
    return root


class TestRadisaAuditOot(unittest.TestCase):
    def test_dry_run_succeeds_without_radisa_installed(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--dry-run", "--jobs", "4"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("[dry-run] jobs=4 strict=True", res.stdout)

        res_bad_to = subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--dry-run", "--timeout", "-1"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_bad_to.returncode, 2)
        self.assertIn("--timeout must be >= 0", res_bad_to.stderr)

    def test_parallel_dedup_cache_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            radisa_root = _install_fake_radisa(td / "radisa_repo", mode="pass", marker="v1")
            bins_dir = td / "bins"
            bins_dir.mkdir()
            cache_dir = td / "cache"
            json_out = td / "summary.json"

            elf_a = _make_fake_amdgpu_elf(b"KERNEL_A")
            elf_b = _make_fake_amdgpu_elf(b"KERNEL_B")
            # Two .so files share elf_a so unique_objects == 2 while total_objects == 3.
            (bins_dir / "lib_one.so").write_bytes(b"HOSTHDR1" + elf_a + b"PAD" + elf_b)
            (bins_dir / "lib_two.so").write_bytes(b"HOSTHDR2" + elf_a)

            cmd = [
                sys.executable, "-B", str(SCRIPT),
                str(bins_dir),
                "--radisa-dir", str(radisa_root),
                "--cache-dir", str(cache_dir),
                "--jobs", "4",
                "--json-out", str(json_out),
            ]
            r1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            s1 = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(s1["status"], "PASS")
            self.assertEqual(s1["total_binaries"], 2)
            self.assertEqual(s1["total_objects"], 3)
            self.assertEqual(s1["unique_objects"], 2)
            self.assertEqual(s1["cached_hits"], 0)
            self.assertEqual(s1["total_kernels"], 3)
            self.assertEqual(s1["total_functions"], 3)
            self.assertEqual(s1["instructions_known"], 126)

            inv_log = radisa_root / "invocations.log"
            self.assertEqual(len(inv_log.read_text(encoding="utf-8").splitlines()), 2)

            # Second run must hit cache for both unique ELFs (zero new invocations).
            r2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            s2 = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(s2["cached_hits"], 2)
            self.assertEqual(len(inv_log.read_text(encoding="utf-8").splitlines()), 2)

            # Modifying radisa/check.py must invalidate the tool fingerprint and rerun.
            (radisa_root / "radisa" / "check.py").write_text("# marker=v2\nMODE = 'pass'\n", encoding="utf-8")
            r3 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(r3.returncode, 0, r3.stderr + r3.stdout)
            s3 = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(s3["cached_hits"], 0)
            self.assertEqual(len(inv_log.read_text(encoding="utf-8").splitlines()), 4)

    def test_error_and_strict_warning_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bins_dir = td / "bins"
            bins_dir.mkdir()
            (bins_dir / "bad.so").write_bytes(b"HDR" + _make_fake_amdgpu_elf(b"FAIL_KERNEL"))
            (bins_dir / "warn.so").write_bytes(b"HDR" + _make_fake_amdgpu_elf(b"WARN_KERNEL"))

            r_fail_repo = _install_fake_radisa(td / "radisa_fail", mode="fail")
            rf = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), str(bins_dir / "bad.so"), "--radisa-dir", str(r_fail_repo), "-j", "2"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rf.returncode, 1, rf.stderr + rf.stdout)
            self.assertIn("MISSING_WAITCNT", rf.stdout)
            self.assertIn("RADISA SUMMARY (FAIL,", rf.stdout)

            r_warn_repo = _install_fake_radisa(td / "radisa_warn", mode="warn")
            rw_strict = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), str(bins_dir / "warn.so"), "--radisa-dir", str(r_warn_repo), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rw_strict.returncode, 1, rw_strict.stderr + rw_strict.stdout)
            self.assertIn("LDS_BARRIER_REVIEW", rw_strict.stdout)

            rw_non_strict = subprocess.run(
                [sys.executable, "-B", str(SCRIPT), str(bins_dir / "warn.so"), "--radisa-dir", str(r_warn_repo), "--no-strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rw_non_strict.returncode, 0, rw_non_strict.stderr + rw_non_strict.stdout)


if __name__ == "__main__":
    unittest.main()
