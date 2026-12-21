#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for CI config/recipe validator, release_notes_draft.py, and release_oot.sh."""

import shutil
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

    def test_validate_recipe_rejects_bad_ktqi_and_retired_exl3i_quantizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_ktqi.recipe"
            bad.write_text(
                "blk.*.attn_k.weight ktqi src=lvl codebook=wrong rate=4.1 rows=bad\n",
                encoding="utf-8",
            )
            errs = validate_ci_configs.validate_recipe_file(bad)
            self.assertTrue(any("codebook=mad" in e for e in errs), errs)
            self.assertTrue(any("rate=" in e for e in errs), errs)
            self.assertTrue(any("rows=" in e for e in errs), errs)

            legacy = Path(tmp) / "legacy_exl3i.recipe"
            legacy.write_text(
                "blk.*.attn_k.weight exl3i src=lvl codebook=mad rate=4\n",
                encoding="utf-8",
            )
            errs_leg = validate_ci_configs.validate_recipe_file(legacy)
            self.assertTrue(any("exl3i" in e and "ktqi" in e and "rad-convert" in e for e in errs_leg), errs_leg)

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

            # ktq_hpack valid host-table rules pass; invalid payload/scale/group/ratio/unknown fail.
            good_hp = Path(tmp) / "good_hpack.recipe"
            good_hp.write_text(
                "token_embd.weight ktq_hpack payload=i8 scale=bf16 group=0 ratio=0.80\n"
                "blk.*.ple_ngram.weight ktq_hpack payload=fp8_e4m3 scale=f32 group=-1 ratio=0.85\n"
                "blk.*.engram_table.weight ktq_hpack payload=bf16 ratio=0.75\n"
                "token_embd.weight rtn codes=i8 block=1x* scale=bf16\n",
                encoding="utf-8",
            )
            self.assertEqual(validate_ci_configs.validate_recipe_file(good_hp), [])

            bad_hp = Path(tmp) / "bad_hpack.recipe"
            bad_hp.write_text(
                "token_embd.weight ktq_hpack payload=i4 scale=f16 group=-1 ratio=1.5 bogus=1\n"
                "blk.*.ple_ngram.weight ktq_hpack payload=bf16 group=32\n",
                encoding="utf-8",
            )
            errs_hp = validate_ci_configs.validate_recipe_file(bad_hp)
            self.assertTrue(any("unknown ktq_hpack option" in e for e in errs_hp), errs_hp)
            self.assertTrue(any("payload=" in e for e in errs_hp), errs_hp)
            self.assertTrue(any("scale=" in e for e in errs_hp), errs_hp)
            self.assertTrue(any("ratio=" in e for e in errs_hp), errs_hp)
            self.assertTrue(any("payload=bf16" in e for e in errs_hp), errs_hp)

    def test_release_notes_draft_lists_contributors(self) -> None:
        if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
            self.skipTest("git binary or .git metadata not available in minimal build environment")
        text = release_notes_draft.render_notes(
            repo=REPO_ROOT,
            version="ktq-2.6.0-r0.6.0-test",
            prev_tag="exl3-2.5.0-r0.5.1",
            head_ref="HEAD",
        )
        self.assertIn("# ktq-2.6.0-r0.6.0-test", text)
        self.assertIn("radiance-ktq-ktq-2.6.0-r0.6.0-test-", text)
        self.assertIn("## Contributors", text)
        self.assertIn("[@keptn42](https://codeberg.org/keptn42)", text)
        self.assertIn("Full contributors list: [CONTRIBUTORS.md](https://codeberg.org/keptn42/radiance-ktq/src/branch/main/CONTRIBUTORS.md)", text)
        self.assertIn("Full Changelog: https://codeberg.org/keptn42/radiance-ktq/compare/exl3-2.5.0-r0.5.1...ktq-2.6.0-r0.6.0-test", text)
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
                    "ktq-2.6.0-r0.6.0-test",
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

    def test_release_notes_maps_hero_reported_by_and_chore(self) -> None:
        if shutil.which("git") is None:
            self.skipTest("git binary not available")
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            env_base = {
                "GIT_AUTHOR_DATE": "2026-12-05T12:00:00Z",
                "GIT_COMMITTER_DATE": "2026-12-05T12:00:00Z",
                "GIT_COMMITTER_NAME": "keptn42",
                "GIT_COMMITTER_EMAIL": "keptn42@noreply.invalid",
            }
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)

            def commit(name: str, email: str, fname: str, msg: str) -> None:
                (repo / fname).write_text(fname + "\n", encoding="utf-8")
                subprocess.run(["git", "-C", str(repo), "add", fname], check=True)
                env = dict(env_base)
                env["GIT_AUTHOR_NAME"] = name
                env["GIT_AUTHOR_EMAIL"] = email
                subprocess.run(
                    ["git", "-C", str(repo), "commit", "-q", "-m", msg],
                    env=env,
                    check=True,
                )

            commit("keptn42", "keptn42@noreply.invalid", "a.txt", "feat(ktqi): initial")
            subprocess.run(["git", "-C", str(repo), "tag", "exl3-2.5.0-r0.5.1"], check=True)
            commit("Hero", "hero@noreply.invalid", "b.txt", "perf(ktqi): faster kernel")
            commit("eddie168168", "eddie@noreply.invalid", "d.txt", "feat(qwen4): f32 router")
            commit("Sergey7210", "sergey@noreply.invalid", "e.txt", "fix(qwen4): hc_read_f32")
            commit("C_Tamas", "ctamas@noreply.invalid", "f.txt", "perf(nemochonk): proposal wave")
            commit(
                "keptn42",
                "keptn42@noreply.invalid",
                "c.txt",
                "chore(cleanup): tidy headers\n\nReported-by: rkcth <https://codeberg.org/rkcth>\n",
            )

            text = release_notes_draft.render_notes(
                repo=repo,
                version="ktq-2.6.0-r0.6.0-test",
                prev_tag="exl3-2.5.0-r0.5.1",
                head_ref="HEAD",
            )
            self.assertIn("## Maintenance", text)
            self.assertIn("chore(cleanup): tidy headers", text)
            self.assertNotIn("## Other", text)
            self.assertIn("[@Hero422](https://codeberg.org/Hero422) (1 commit): perf(ktqi): faster kernel", text)
            self.assertIn("[@eddie168](https://codeberg.org/eddie168) (1 commit): feat(qwen4): f32 router", text)
            self.assertIn("[@Sergey7210](https://codeberg.org/Sergey7210) (1 commit): fix(qwen4): hc_read_f32", text)
            self.assertIn("[@C_Tamas](https://codeberg.org/C_Tamas) (1 commit): perf(nemochonk): proposal wave", text)
            self.assertIn("[@keptn42](https://codeberg.org/keptn42) (1 commit): chore(cleanup): tidy headers", text)
            self.assertIn("[@rkcth](https://codeberg.org/rkcth) (reported): chore(cleanup): tidy headers", text)
            self.assertIn("Full contributors list: [CONTRIBUTORS.md](https://codeberg.org/keptn42/radiance-ktq/src/branch/main/CONTRIBUTORS.md)", text)
            self.assertIn("Full Changelog: https://codeberg.org/keptn42/radiance-ktq/compare/exl3-2.5.0-r0.5.1...ktq-2.6.0-r0.6.0-test", text)

        # Also verify real commit 34a576e credits rkcth from its Reported-by trailer when present.
        if (REPO_ROOT / ".git").exists():
            chk = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "34a576e^{commit}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode == 0:
                contribs = release_notes_draft.collect_contributors(REPO_ROOT, "34a576e~1..34a576e")
                md_links = [md for _disp, _cnt, md in contribs]
                self.assertIn("[@rkcth](https://codeberg.org/rkcth)", md_links)

    def test_package_release_includes_changelog_docs_and_licenses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            out = Path(tmp) / "out"
            plugins = [
                "kernels/ktqi.so",
                "kernels/libr4d_hy4flash.so",
                "kernels/libr4d_ricursive.so",
                "kernels/libr4d_qwen4moe.so",
                "kernels/libr4d_qwen4_prefill.so",
                "kernels/libr4d_bailing.so",
                "kernels/libr4d_deepseek41.so",
                "kernels/libr4d_museglimmer.so",
                "kernels/libr4d_nemochonk.so",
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
            for rel_path in plugins:
                p = home / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"ELF-TEST")

            res = subprocess.run(
                [
                    "bash",
                    str(TOOLS_DIR / "package_release.sh"),
                    str(home),
                    "ktq-2.6.0-r0.6.0-test",
                    "linux-x86_64-gfx1201",
                    str(out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            pkg = "radiance-ktq-ktq-2.6.0-r0.6.0-test-linux-x86_64-gfx1201"
            tarball = out / f"{pkg}.tar.gz"
            sha_file = out / f"{pkg}.tar.gz.sha256"
            self.assertTrue(tarball.is_file())
            self.assertTrue(sha_file.is_file())

            with tarfile.open(tarball, "r:gz") as tf:
                names = set(tf.getnames())

            for required in (
                f"{pkg}/README.md",
                f"{pkg}/CHANGELOG.md",
                f"{pkg}/CONTRIBUTORS.md",
                f"{pkg}/LICENSE",
                f"{pkg}/NOTICE",
                f"{pkg}/LICENSES/MIT-exllamav3.txt",
                f"{pkg}/docs/BUILD.md",
                f"{pkg}/docs/ENVIRONMENT.md",
                f"{pkg}/docs/FEATURE_PARITY.md",
                f"{pkg}/docs/GLOSSARY.md",
                f"{pkg}/examples/README.md",
            ):
                self.assertIn(required, names, f"Missing {required} in release tarball")


if __name__ == "__main__":
    unittest.main()
