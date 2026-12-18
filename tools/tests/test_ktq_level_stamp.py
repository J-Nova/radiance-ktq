#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Host unit tests for tools/ktq_level_stamp.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
STAMPER = TOOLS_DIR / "ktq_level_stamp.py"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import ktq_level_stamp  # noqa: E402


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-I", str(STAMPER), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


class KtqLevelStampTest(unittest.TestCase):
    def test_agrees_formats(self):
        mad_a = ktq_level_stamp.MAD_A
        mad_b = ktq_level_stamp.MAD_B

        self.assertTrue(ktq_level_stamp.agrees([{"args": {"codebook": "mad"}}]))
        self.assertTrue(
            ktq_level_stamp.agrees(
                [{"args": {"codebook": "mad", "mad_a": mad_a, "mad_b": mad_b}}]
            )
        )
        self.assertTrue(
            ktq_level_stamp.agrees(
                [{"args": {"codebook": "mad", "mad": {"a": "0xd0474b", "b": "0x2545f491"}}}]
            )
        )
        self.assertTrue(
            ktq_level_stamp.agrees(
                [{"args": {"codebook": "hash", "hash": "d0474b-2545f491"}}]
            )
        )
        self.assertTrue(
            ktq_level_stamp.agrees(
                [
                    {"args": {"codebook": "other"}},
                    {"args": {"codebook": "hash", "hash": "d0474b-2545f491"}},
                ]
            )
        )

        bad_stamps = [
            [],
            {},
            [{"args": None}],
            [{"args": {"codebook": "other"}}],
            [{"args": {"codebook": "hash"}}],
            [{"args": {"codebook": "hash", "hash": "0d0474b-2545f491"}}],
            [{"args": {"codebook": "hash", "hash": "d0474b-2545f491-m1bdfe861"}}],
            [{"args": {"codebook": "mad", "mad_a": mad_a, "mad_b": 1}}],
            [{"args": {"codebook": "mad", "mad": {"a": "0xb5297b", "b": "0x2545f491"}}}],
            [{"args": {"codebook": "mad", "mad_a": " 13649739", "mad_b": mad_b}}],
            [{"args": {"codebook": "mad", "mad_a": "0xd0474b\n", "mad_b": mad_b}}],
            [{"args": {"codebook": "mad", "mad_a": "0xd0474b ", "mad_b": mad_b}}],
            [{"args": {"codebook": "mad", "mad_a": "13_649_739", "mad_b": mad_b}}],
            [{"args": {"codebook": "mad", "mad_a": True, "mad_b": mad_b}}],
        ]
        for s in bad_stamps:
            self.assertFalse(ktq_level_stamp.agrees(s), f"expected False for {s!r}")

    def test_cli_stamp_idempotent_atomic_and_config_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            lvl = Path(tmp) / "lvl"
            lvl.mkdir()
            (lvl / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "exl3"}}),
                encoding="utf-8",
            )
            res = _run_cli(str(lvl))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            stamp_path = lvl / "stamp.json"
            self.assertTrue(stamp_path.is_file())
            stamp_data = json.loads(stamp_path.read_text(encoding="utf-8"))
            self.assertTrue(ktq_level_stamp.agrees(stamp_data))
            self.assertEqual([p.name for p in lvl.glob(".stamp.json.*")], [])

            # Re-running is idempotent.
            res2 = _run_cli(str(lvl))
            self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
            self.assertIn("already carries the mad stamp", res2.stdout)

            # Re-running against an existing valid hash stamp is idempotent.
            stamp_path.write_text(
                json.dumps([{"args": {"codebook": "hash", "hash": "d0474b-2545f491"}}]),
                encoding="utf-8",
            )
            res_hash = _run_cli(str(lvl))
            self.assertEqual(res_hash.returncode, 0, res_hash.stderr + res_hash.stdout)
            self.assertIn("already carries the mad stamp", res_hash.stdout)

            # Refuses to overwrite mismatched stamp.json.
            stamp_path.write_text(
                json.dumps([{"args": {"codebook": "other"}}]),
                encoding="utf-8",
            )
            res_mismatch = _run_cli(str(lvl))
            self.assertNotEqual(res_mismatch.returncode, 0)
            self.assertIn("refusing to overwrite", res_mismatch.stderr)

            # Refuses wrong quant_method in config.json.
            stamp_path.unlink()
            (lvl / "config.json").write_text(
                json.dumps({"quantization_config": {"quant_method": "fp8"}}),
                encoding="utf-8",
            )
            res_cfg = _run_cli(str(lvl))
            self.assertNotEqual(res_cfg.returncode, 0)
            self.assertIn("quant_method", res_cfg.stderr)

            # Works cleanly when config.json is absent.
            (lvl / "config.json").unlink()
            res_nocfg = _run_cli(str(lvl))
            self.assertEqual(res_nocfg.returncode, 0, res_nocfg.stderr + res_nocfg.stdout)
            self.assertTrue(stamp_path.is_file())

            # Refuses corrupt stamp.json without overwriting it.
            stamp_path.write_text("{not valid json", encoding="utf-8")
            res_bad_stamp = _run_cli(str(lvl))
            self.assertNotEqual(res_bad_stamp.returncode, 0)

            # Refuses corrupt config.json.
            stamp_path.unlink()
            (lvl / "config.json").write_text("{not valid json", encoding="utf-8")
            res_bad_cfg = _run_cli(str(lvl))
            self.assertNotEqual(res_bad_cfg.returncode, 0)

            # Refuses nonexistent directory.
            res_missing = _run_cli(str(Path(tmp) / "does-not-exist"))
            self.assertNotEqual(res_missing.returncode, 0)


if __name__ == "__main__":
    unittest.main()
