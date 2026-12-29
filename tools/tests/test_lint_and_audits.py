#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Unit tests for lint_repo.py, spill_audit_oot.py, chain_scalar_audit_oot.py, and validate_ci_configs.py."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import chain_scalar_audit_oot as csa  # noqa: E402
import lint_repo as lr  # noqa: E402
import spill_audit_oot as sao  # noqa: E402
import validate_ci_configs as vcc  # noqa: E402


class TestLintAndAudits(unittest.TestCase):
    def test_lint_repo_passes_clean_on_monorepo(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            errors, n_md, n_ascii = lr.run_lint(str(REPO_ROOT), privacy=True)
        res_warns = [w for w in caught if issubclass(w.category, ResourceWarning)]
        self.assertEqual(res_warns, [], f"unexpected ResourceWarning(s): {res_warns}")
        self.assertEqual(errors, [], "\n".join(errors))
        self.assertGreaterEqual(n_md, 20)
        self.assertGreaterEqual(n_ascii, 100)

    def test_lint_repo_anchor_and_ref_link_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text(
                "# Title\n\n## Good Heading\n\n"
                "See [ok](#good-heading) and [bad](#missing-heading) and [ref][r1] and [undef][r2].\n\n"
                "[r1]: other.md#target-sec\n",
                encoding="utf-8",
            )
            (root / "other.md").write_text("# Other\n\n## Target Sec\n", encoding="utf-8")
            errors: list[str] = []
            cache: dict[str, set[str]] = {}
            lr.check_markdown(str(root / "README.md"), errors, cache, str(root))
            self.assertTrue(any("missing-heading" in e for e in errors), errors)
            self.assertTrue(any("undefined reference link '[r2]'" in e for e in errors), errors)
            self.assertFalse(any("good-heading" in e for e in errors), errors)
            self.assertFalse(any("target-sec" in e for e in errors), errors)

    def test_lint_repo_privacy_and_legacy_scans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "doc.md"
            sample.write_text(
                "Host vm125 and forge-pi use /mnt/archiv/x and https://example.invalid/org/ktq-tooling and exl3i.\n",
                encoding="utf-8",
            )
            p_errs: list[str] = []
            lr.check_privacy([str(sample)], p_errs, str(root))
            self.assertEqual(len(p_errs), 4, p_errs)

            l_errs: list[str] = []
            lr.check_legacy_names([str(sample)], l_errs, str(root))
            self.assertEqual(len(l_errs), 1, l_errs)

    def test_lint_repo_spdx_header_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "good.cpp"
            good.write_text(
                "// SPDX-License-Identifier: Apache-2.0\n"
                "// SPDX-FileCopyrightText: Copyright 2026 keptn42\n"
                "// SPDX-FileCopyrightText: Copyright 2026 Hero422\n"
                "int f() { return 0; }\n",
                encoding="utf-8",
            )
            good_template = root / "ident.cpp.in"
            good_template.write_text(
                "// SPDX-License-Identifier: Apache-2.0 AND MIT\n"
                "// SPDX-FileCopyrightText: Copyright 2026 keptn42\n",
                encoding="utf-8",
            )
            bad_template = root / "bad.cpp.in"
            bad_template.write_text("// missing headers\n", encoding="utf-8")
            bad_docker = root / "Dockerfile.custom"
            bad_docker.write_text("FROM scratch\n", encoding="utf-8")
            bad_cmake = root / "CMakeLists.txt"
            bad_cmake.write_text("project(demo)\n", encoding="utf-8")
            malformed_copy = root / "bad_copy.c"
            malformed_copy.write_text(
                "/* SPDX-License-Identifier: Apache-2.0 */\n"
                "/* SPDX-FileCopyrightText: */\n",
                encoding="utf-8",
            )
            bad_lic = root / "bad_lic.c"
            bad_lic.write_text(
                "// SPDX-License-Identifier: GPL-3.0-only\n"
                "// SPDX-FileCopyrightText: Copyright 2026 keptn42\n",
                encoding="utf-8",
            )
            missing_copy = root / "no_copy.py"
            missing_copy.write_text(
                "#!/usr/bin/env python3\n"
                "# SPDX-License-Identifier: Apache-2.0\n"
                "print('ok')\n",
                encoding="utf-8",
            )
            missing_both = root / "empty_hdr.h"
            missing_both.write_text("#pragma once\n", encoding="utf-8")
            md = root / "README.md"
            md.write_text("# Not a code file\n", encoding="utf-8")

            errs: list[str] = []
            lr.check_spdx_headers(
                [
                    str(good),
                    str(good_template),
                    str(bad_template),
                    str(bad_docker),
                    str(bad_cmake),
                    str(malformed_copy),
                    str(bad_lic),
                    str(missing_copy),
                    str(missing_both),
                    str(md),
                ],
                errs,
                str(root),
            )
            self.assertFalse(any("good.cpp" in e for e in errs), errs)
            self.assertFalse(any("ident.cpp.in" in e for e in errs), errs)
            self.assertFalse(any("README.md" in e for e in errs), errs)
            self.assertTrue(any("bad.cpp.in" in e and "SPDX-License-Identifier" in e for e in errs), errs)
            self.assertTrue(any("Dockerfile.custom" in e and "SPDX-License-Identifier" in e for e in errs), errs)
            self.assertTrue(any("CMakeLists.txt" in e and "SPDX-FileCopyrightText" in e for e in errs), errs)
            self.assertTrue(any("bad_copy.c" in e and "SPDX-FileCopyrightText" in e for e in errs), errs)
            self.assertTrue(any("bad_lic.c" in e and "SPDX-License-Identifier" in e for e in errs), errs)
            self.assertTrue(any("no_copy.py" in e and "SPDX-FileCopyrightText" in e for e in errs), errs)
            self.assertTrue(any("empty_hdr.h" in e and "SPDX-License-Identifier" in e for e in errs), errs)
            self.assertTrue(any("empty_hdr.h" in e and "SPDX-FileCopyrightText" in e for e in errs), errs)

            # Verify ASCII_ALLOWLIST files still receive SPDX checks in run_lint() (non-git fallback).
            allow_hdr = root / "plugins" / "hyv4flash_ktq" / "chat.h"
            allow_hdr.parent.mkdir(parents=True)
            allow_hdr.write_text("// non-ascii UTF-8: \xc3\xa4\n", encoding="utf-8")
            fallback_errs, _, _ = lr.run_lint(str(root))
            self.assertTrue(
                any("plugins/hyv4flash_ktq/chat.h" in e and "SPDX-License-Identifier" in e for e in fallback_errs),
                fallback_errs,
            )
            self.assertFalse(
                any("plugins/hyv4flash_ktq/chat.h" in e and "non-ASCII" in e for e in fallback_errs),
                fallback_errs,
            )

    @staticmethod
    def _code_object(kernel: str, rsrc1: int) -> bytes:
        """Build a minimal EM_AMDGPU ELF with one kernel descriptor in .rodata."""
        descriptor = bytearray(64)
        struct.pack_into("<I", descriptor, 48, rsrc1)
        names = b"\0" + kernel.encode() + b".kd\0"
        symbol = struct.pack("<IBBHQQ", 1, 0x11, 0, 1, 0x1000, 64)
        rodata, dynsym = 64, 128
        dynstr = dynsym + len(symbol)
        shoff = dynstr + len(names)
        header = bytearray(64)
        header[:8] = b"\x7fELF\x02\x01\x01\x40"
        struct.pack_into("<HH", header, 16, 3, 224)
        struct.pack_into("<Q", header, 40, shoff)
        struct.pack_into("<HH", header, 58, 64, 4)
        sections = [
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            (0, 1, 2, 0x1000, rodata, 64, 0, 0, 64, 0),
            (0, 11, 2, 0, dynsym, len(symbol), 3, 0, 8, 24),
            (0, 3, 2, 0, dynstr, len(names), 0, 0, 1, 0),
        ]
        table = b"".join(struct.pack("<IIQQQQIIQQ", *sec) for sec in sections)
        return bytes(header) + bytes(descriptor) + symbol + names + table

    def test_spill_audit_note_parser_and_waterfall(self) -> None:
        sample_notes = """
amdhsa.kernels:
  - .name: clean_kernel
    .private_segment_fixed_size: 0
    .vgpr_count: 64
    .sgpr_count: 40
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
  - .name: scratch_only_kernel
    .private_segment_fixed_size: 16
    .vgpr_count: 96
    .sgpr_count: 48
    .vgpr_spill_count: 0
    .sgpr_spill_count: 0
  - .name: spilling_kernel
    .private_segment_fixed_size: 32
    .vgpr_count: 256
    .sgpr_count: 80
    .vgpr_spill_count: 4
    .sgpr_spill_count: 0
"""
        parsed = sao.parse_amdhsa_notes(sample_notes)
        self.assertEqual(set(parsed), {"clean_kernel", "scratch_only_kernel", "spilling_kernel"})
        self.assertFalse(sao.is_spilling(parsed["clean_kernel"]))
        self.assertFalse(sao.has_scratch(parsed["clean_kernel"]))
        self.assertFalse(sao.is_spilling(parsed["scratch_only_kernel"]))
        self.assertTrue(sao.has_scratch(parsed["scratch_only_kernel"]))
        self.assertTrue(sao.is_spilling(parsed["spilling_kernel"]))
        self.assertTrue(sao.has_scratch(parsed["spilling_kernel"]))

        disasm = """
0000000000000000 <kern_a>:
    s_nop 0
    v_cmpx_eq_u64 v[0:1], s[2:3]
    v_cmpx_eq_u64 v[0:1], s[2:3]
0000000000000100 <kern_b>:
    s_endpgm
"""
        wf = sao.count_waterfall_loops(disasm)
        self.assertEqual(wf, {"kern_a": 2})

        # CLI --check-waterfall must print offending symbols and exit 1 when waterfalls > 0.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_so = root / "fake.so"
            fake_so.write_bytes(b"stub")
            orig_find = sao.find_llvm_tool
            orig_audit = sao.audit_binary
            try:
                sao.find_llvm_tool = lambda name: f"/fake/{name}"
                sao.audit_binary = lambda path, readobj, objdump=None, check_waterfall=False, max_vgpr=0, check_ttmp7=False: {
                    "binary": str(path),
                    "code_objects": 1,
                    "kernel_count": 2,
                    "max_vgpr": 224,
                    "spilling_count": 0,
                    "spilling": {},
                    "scratch_count": 0,
                    "scratch": {},
                    "over_vgpr_count": 1 if (max_vgpr > 0 and 224 > max_vgpr) else 0,
                    "over_vgpr": {"kern_a": {".vgpr_count": 224}} if (max_vgpr > 0 and 224 > max_vgpr) else {},
                    "waterfall_count": 1 if check_waterfall else 0,
                    "waterfalls": {"kern_a": 2} if check_waterfall else {},
                    "ttmp7_count": 1 if check_ttmp7 else 0,
                    "ttmp7": {"kern_a": 2} if check_ttmp7 else {},
                }
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = sao.main([str(fake_so), "--check-waterfall"])
                out = buf.getvalue()
                self.assertEqual(rc, 1, out)
                self.assertIn("WATERFALL: kern_a loops=2", out)

                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = sao.main([str(fake_so), "--max-vgpr", "192", "--check-ttmp7"])
                out2 = buf2.getvalue()
                self.assertEqual(rc2, 1, out2)
                self.assertIn("OVER_VGPR: kern_a vgpr=224 limit=192", out2)
                self.assertIn("TTMP7: kern_a ops=2", out2)
            finally:
                sao.find_llvm_tool = orig_find
                sao.audit_binary = orig_audit

        self.assertFalse(sao.exceeds_vgpr_cap(parsed["clean_kernel"], 192))
        self.assertTrue(sao.exceeds_vgpr_cap(parsed["spilling_kernel"], 192))

        # Reserved VGPRs come from the kernel descriptor: 27 -> (27 + 1) * 8 = 224.
        co = self._code_object("padded_kernel", rsrc1=0x60AF0000 | 27)
        self.assertEqual(sao.reserved_vgprs(co), {"padded_kernel": 224})
        self.assertEqual(sao.extract_amdgpu_elfs(b"host" + co), [co])
        self.assertTrue(sao.exceeds_vgpr_cap({".vgpr_count": 140, "reserved_vgpr": 224}, 192))
        self.assertFalse(sao.exceeds_vgpr_cap({".vgpr_count": 140, "reserved_vgpr": 192}, 192))
        ttmp_dis = """
0000000000000000 <grid2d_kern>:
    s_lshr_b32 s2, ttmp7, 16
    s_and_b32 s3, ttmp7, 0xffff
0000000000000100 <grid1d_kern>:
    s_endpgm
"""
        self.assertEqual(sao.count_ttmp7_ops(ttmp_dis), {"grid2d_kern": 2})

    def test_chain_scalar_audit_substitutes_gfx1201_offload_arch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            recorded: list[list[str]] = []

            class _Res:
                returncode = 0
                stderr = ""

            orig_run = csa.subprocess.run
            try:
                def _fake_run(cmd, cwd=None, capture_output=True, text=True):
                    recorded.append(list(cmd))
                    return _Res()

                csa.subprocess.run = _fake_run
                entry = {
                    "file": "/repo/plugins/libr4d_ricursive/demo.hip",
                    "directory": str(root),
                    "command": "hipcc --offload-arch=gfx1100 -c /repo/plugins/libr4d_ricursive/demo.hip -o demo.o",
                }
                out_s, ok = csa.compile_unit(entry, str(out), reuse=False)
                self.assertTrue(ok)
                self.assertIsNotNone(out_s)
                self.assertEqual(len(recorded), 1)
                self.assertIn("--offload-arch=gfx1201", recorded[0])
                self.assertNotIn("--offload-arch=gfx1100", recorded[0])
            finally:
                csa.subprocess.run = orig_run

    def test_chain_scalar_audit_detects_scalar_load_behind_acquire(self) -> None:
        self.assertEqual(csa.sregs("s[4:7]"), [4, 5, 6, 7])
        self.assertEqual(csa.sregs("s12"), [12])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bd = root / "build"
            out = root / "out"
            bd.mkdir()
            out.mkdir()
            src_file = "/repo/plugins/ktqi/demo.hip"
            cc = [{"file": src_file, "directory": str(bd), "command": f"hipcc -c {src_file}"}]
            (bd / "compile_commands.json").write_text(json.dumps(cc), encoding="utf-8")
            asm_path = out / csa.unit_asm_name(src_file)

            # Bad case: no s_dcache_inv and s_load from non-kernarg register s[4:5] after global_inv SCOPE_DEV
            asm_path.write_text(
                "_Z4bad_I8r4dchainEvv: ; @bad\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_load_b32 s6, s[4:5], 0x0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_bad = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
            self.assertIn("behind the acquire 1", r_bad.stdout)

            # Bad case: pre-acquire s_dcache_inv (for kernarg record flush) must NOT mask
            # a missing post-acquire s_dcache_inv when a non-kernarg scalar load follows global_inv.
            asm_path.write_text(
                "_Z8bad_pre_I8r4dchainEvv: ; @bad_pre\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_load_b32 s6, s[4:5], 0x0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_bad_pre = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad_pre.returncode, 1, r_bad_pre.stdout + r_bad_pre.stderr)
            self.assertIn("behind the acquire 1", r_bad_pre.stdout)

            # Good case: entry flush ahead of s[0:1] kernarg/record read + post-acquire s_dcache_inv
            asm_path.write_text(
                "_Z5good_I8r4dchainEvv: ; @good\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_load_b32 s6, s[4:5], 0x0\n"
                "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_good = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_good.returncode, 0, r_good.stdout + r_good.stderr)
            self.assertIn("unflushed s[0:1] loads 0", r_good.stdout)
            self.assertIn("behind the acquire 0", r_good.stdout)

            # Rule 1 bad case A: RadChainRec read (offset >= 992) before s_dcache_inv + s_wait_kmcnt
            asm_path.write_text(
                "_Z8bad_rec_I8r4dchainEvv: ; @bad_rec\n"
                "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_bad_rec = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad_rec.returncode, 1, r_bad_rec.stdout + r_bad_rec.stderr)
            self.assertIn("Rule 1: record read from s[0:1]", r_bad_rec.stdout)
            self.assertIn("unflushed s[0:1] loads 1", r_bad_rec.stdout)

            # Rule 1 bad case B: pre-wait kernarg read (offset < 992) before r4d_chain_wait() entry flush
            asm_path.write_text(
                "_Z9bad_karg_I8r4dchainEvv: ; @bad_karg\n"
                "\ts_load_b64 s[4:5], s[0:1], 0x0\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_bad_karg = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad_karg.returncode, 1, r_bad_karg.stdout + r_bad_karg.stderr)
            self.assertIn("Rule 1: pre-wait kernarg read from s[0:1]", r_bad_karg.stdout)
            self.assertIn("unflushed s[0:1] loads 1", r_bad_karg.stdout)

            # Rule 1 bad case C: s_dcache_inv without s_wait_kmcnt 0x0 before s[0:1] read
            asm_path.write_text(
                "_Z11bad_nokmcntI8r4dchainEvv: ; @bad_nokmcnt\n"
                "\ts_dcache_inv\n"
                "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n"
                "\ts_wait_kmcnt 0x0\n"
                "\tglobal_inv scope:SCOPE_DEV\n"
                "\ts_dcache_inv\n"
                "\ts_wait_kmcnt 0x0\n"
                "\ts_endpgm\n",
                encoding="utf-8",
            )
            r_bad_km = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), str(bd), str(out), "--reuse", "--check"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad_km.returncode, 1, r_bad_km.stdout + r_bad_km.stderr)
            self.assertIn("unflushed s[0:1] loads 1", r_bad_km.stdout)

            # Built-in --self-test mode passes cleanly without needing a HIP build
            r_self = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "tools/chain_scalar_audit_oot.py"), "--self-test"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_self.returncode, 0, r_self.stdout + r_self.stderr)
            self.assertIn("0 mismatch(es)", r_self.stdout)

    def test_validate_ci_configs_kernels_order_and_placeholder_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.yaml"
            p.write_text(
                "server:\n"
                "  host: 127.0.0.1\n"
                "  port: 8080\n"
                "  kernels: \"libr4d,libr4d_hy4flash,bogus_kern\"\n"
                "models:\n"
                "  demo:\n"
                "    model: /mnt/archiv/local.rad\n",
                encoding="utf-8",
            )
            errs = vcc.validate_example_yaml(p)
            self.assertTrue(any("unknown kernel plugin 'bogus_kern'" in e for e in errs), errs)
            self.assertTrue(any("must precede 'libr4d'" in e for e in errs), errs)
            self.assertTrue(any("placeholder path" in e for e in errs), errs)

    def test_validate_changelog_format_and_duplicates(self) -> None:
        self.assertEqual(vcc.validate_changelog(REPO_ROOT / "CHANGELOG.md"), [])
        self.assertEqual(vcc.validate_contributors_doc(REPO_ROOT / "CONTRIBUTORS.md"), [])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "CHANGELOG.md"
            p.write_text(
                "# Changelog\n\n"
                "## ktq-2.8.0-r0.6.4 (2026-12-09)\n\n"
                "### Contributors\n"
                "- [@keptn42](https://codeberg.org/keptn42)\n\n"
                "## ktq-2.8.0-r0.6.4 (2026-12-09)\n\n- Dup\n\n"
                "## Bad Heading\n",
                encoding="utf-8",
            )
            errs = vcc.validate_changelog(p)
            self.assertTrue(any("duplicate changelog heading" in e for e in errs), errs)
            self.assertTrue(any("malformed release heading" in e for e in errs), errs)
            self.assertTrue(any("short contribution summary" in e for e in errs), errs)
            self.assertTrue(any("must link CONTRIBUTORS.md" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
