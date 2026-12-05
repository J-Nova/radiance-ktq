#!/usr/bin/env python3
"""CPU unit tests for CI config/recipe validator, release_notes_draft.py, and release_oot.sh."""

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

import release_notes_draft  # noqa: E402
import validate_ci_configs  # noqa: E402


class TestReleasePipelineAndCiConfig(unittest.TestCase):
    def test_validate_ci_configs_passes_on_repo(self) -> None:
        res = subprocess.run(
            [sys.executable, "-B", str(TOOLS_DIR / "validate_ci_configs.py"), str(REPO_ROOT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("CI CONFIG CHECK OK:", res.stdout)

    def test_validate_example_yaml_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text(
                "server:\n  host: 0.0.0.0\n  bogus-server-key: 1\n"
                "models:\n  m:\n    model: foo.rad\n    typo-model-key: true\n",
                encoding="utf-8",
            )
            errs = validate_ci_configs.validate_example_yaml(bad)
            self.assertTrue(any("bogus-server-key" in e for e in errs), errs)
            self.assertTrue(any("typo-model-key" in e for e in errs), errs)

            good = Path(tmp) / "good.yaml"
            good.write_text(
                "x-custom-note: ok\n"
                "server:\n  host: 0.0.0.0\n  port: 8080\n  kernels: \"libr4d,libavx,ktqi,spechub\"\n"
                "memory:\n  host-mib: 65536\n"
                "models:\n  q4:\n    model: qwen4.rad\n    tp: 2\n    kv-cache-dtype: i6r\n",
                encoding="utf-8",
            )
            self.assertEqual(validate_ci_configs.validate_example_yaml(good), [])

            # Exercise stdlib fallback parser directly (minimal containers without PyYAML).
            saved_yaml = validate_ci_configs.yaml
            try:
                validate_ci_configs.yaml = None
                errs_fb = validate_ci_configs.validate_example_yaml(bad)
                self.assertTrue(any("bogus-server-key" in e for e in errs_fb), errs_fb)
                self.assertTrue(any("typo-model-key" in e for e in errs_fb), errs_fb)
                self.assertEqual(validate_ci_configs.validate_example_yaml(good), [])
                for ex in sorted((REPO_ROOT / "examples").glob("*.yaml")):
                    self.assertEqual(validate_ci_configs.validate_example_yaml(ex), [], str(ex))

                # Edge cases: document markers, colons in model keys, escaped quotes, multiline scalars, bad indent.
                edge_ok = Path(tmp) / "edge_ok.yaml"
                edge_ok.write_text(
                    "---\n"
                    "x-note: |\n"
                    "  multiline text: with colons\n"
                    "server:\n"
                    "  host: \"127.0.0.1 \\\" # not a comment\"\n"
                    "  port: 8080\n"
                    "models:\n"
                    "  qwen4:35b:\n"
                    "    model: qwen4.rad\n"
                    "    tp: 2\n"
                    "...\n",
                    encoding="utf-8",
                )
                self.assertEqual(validate_ci_configs.validate_example_yaml(edge_ok), [])

                edge_bad_indent = Path(tmp) / "edge_bad_indent.yaml"
                edge_bad_indent.write_text(
                    "server:\n"
                    "  host: 0.0.0.0\n"
                    "   port: 8080\n",
                    encoding="utf-8",
                )
                errs_ind = validate_ci_configs.validate_example_yaml(edge_bad_indent)
                self.assertTrue(any("inconsistent indentation" in e for e in errs_ind), errs_ind)
            finally:
                validate_ci_configs.yaml = saved_yaml

    def test_validate_recipe_rejects_bad_ktqi_and_legacy_exl3i_options(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for kw in ("ktqi", "exl3i"):
                bad = Path(tmp) / f"bad_{kw}.recipe"
                bad.write_text(
                    f"blk.*.attn_k.weight {kw} src=lvl codebook=wrong rate=4.1 rows=bad\n",
                    encoding="utf-8",
                )
                errs = validate_ci_configs.validate_recipe_file(bad)
                self.assertTrue(any("codebook=mad" in e for e in errs), errs)
                self.assertTrue(any("rate=" in e for e in errs), errs)
                self.assertTrue(any("rows=" in e for e in errs), errs)

            # Sub-1 canonical rates are accepted; non-canonical spellings such as 4.0 are rejected.
            good_rates = Path(tmp) / "good_rates.recipe"
            good_rates.write_text(
                "blk.*.attn_k.weight ktqi src=lvl codebook=mad rate=0.125\n"
                "blk.*.attn_v.weight ktqi src=lvl codebook=mad rate=0.875\n"
                "blk.*.attn_q.weight ktqi src=lvl codebook=mad rate=4\n"
                "blk.*.attn_o.weight ktqi src=lvl codebook=mad rate=8\n",
                encoding="utf-8",
            )
            self.assertEqual(validate_ci_configs.validate_recipe_file(good_rates), [])

            for bad_rate in ("4.0", "1.0", "8.0", "0.0625", "0", "8.125", "4.250"):
                non_canon = Path(tmp) / f"bad_rate_{bad_rate}.recipe"
                non_canon.write_text(
                    f"blk.*.attn_k.weight ktqi src=lvl codebook=mad rate={bad_rate}\n",
                    encoding="utf-8",
                )
                errs_r = validate_ci_configs.validate_recipe_file(non_canon)
                self.assertTrue(any("rate=" in e for e in errs_r), (bad_rate, errs_r))

    def test_release_notes_draft_lists_contributors(self) -> None:
        if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
            self.skipTest("git binary or .git metadata not available in minimal build environment")
        text = release_notes_draft.render_notes(
            repo=REPO_ROOT,
            version="ktq-2.5.0-r0.6.0-test",
            prev_tag="exl3-2.5.0-r0.5.1",
            head_ref="HEAD",
        )
        self.assertIn("# ktq-2.5.0-r0.6.0-test", text)
        self.assertIn("radiance-ktq-oot-ktq-2.5.0-r0.6.0-test-", text)
        self.assertIn("## Contributors", text)
        self.assertIn("[@keptn42](https://codeberg.org/keptn42)", text)
        # Strict ASCII hygiene.
        for bad_ch in ("\u2014", "\u2013", "\u00b7", "\u2022", "\u2026"):
            self.assertNotIn(bad_ch, text)

    def test_release_oot_dry_run_and_notes_output(self) -> None:
        if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
            self.skipTest("git binary or .git metadata not available in minimal build environment")
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes.md"
            res = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "release_oot.sh"),
                    "--dry-run",
                    "--version",
                    "ktq-2.5.0-r0.6.0-test",
                    "--prev-tag",
                    "exl3-2.5.0-r0.5.1",
                    "--notes-out",
                    str(notes),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("tools/verify_oot.sh", res.stdout)
            self.assertIn("tools/package_release.sh", res.stdout)
            self.assertIn("tools/smoke_docker_oot.sh --tarball", res.stdout)
            self.assertTrue(notes.is_file())
            self.assertIn("## Contributors", notes.read_text(encoding="utf-8"))

        # Missing --version must fail.
        res_missing = subprocess.run(
            ["bash", str(TOOLS_DIR / "release_oot.sh"), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_missing.returncode, 0)


if __name__ == "__main__":
    unittest.main()
