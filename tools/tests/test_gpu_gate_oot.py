#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for tools/gpu_gate_oot.sh (dry-run, arg guards, and report generation)."""

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
GPU_GATE = TOOLS_DIR / "gpu_gate_oot.sh"
CHAIN_CHECK = TOOLS_DIR / "gpu_check_chaining_matrix.sh"
KDA_CHECK = TOOLS_DIR / "gpu_check_kda_fusion.sh"


class TestGpuGateOot(unittest.TestCase):
    def test_bash_syntax_clean(self) -> None:
        for script in (GPU_GATE, CHAIN_CHECK, KDA_CHECK):
            res = subprocess.run(
                ["bash", "-n", str(script)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{script.name}: {res.stderr}")

    def test_dry_run_default_zero_args(self) -> None:
        res = subprocess.run(
            ["bash", str(GPU_GATE), "--dry-run"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("suite=quick", res.stdout)
        self.assertIn("cards=0 (devs=0) tp=1 cpuset=unset", res.stdout)
        self.assertIn("card locks: none (dedicated host mode)", res.stdout)
        self.assertIn("stage=ctest_gpu_quick", res.stdout)
        self.assertIn("GPU GATE DRY-RUN OK", res.stdout)

    def test_helper_scripts_dry_run_neutral_defaults_and_locks(self) -> None:
        for script in (CHAIN_CHECK, KDA_CHECK):
            res = subprocess.run(
                ["bash", str(script), "--dry-run"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{script.name}: {res.stderr + res.stdout}")
            self.assertIn("tp=1", res.stdout)
            self.assertIn("cards=0 (devs=0, locks=none)", res.stdout)
            self.assertIn("cpuset-cpus=unset", res.stdout)
            self.assertIn("dedicated host mode", res.stdout)
            for legacy in ("zeig", "nimm", "gib", "k01", "k23", "8-19"):
                self.assertNotIn(legacy, res.stdout)

            res_locked = subprocess.run(
                [
                    "bash",
                    str(script),
                    "--dry-run",
                    "--cards",
                    "0,1",
                    "--tp",
                    "2",
                    "--cpuset-cpus",
                    "0-7",
                    "--lock-cmd",
                    "/tmp/card-lock.sh",
                    "--lock-names",
                    "pair01",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_locked.returncode, 0, f"{script.name}: {res_locked.stderr + res_locked.stdout}")
            self.assertIn("bash /tmp/card-lock.sh status", res_locked.stdout)
            self.assertIn("bash /tmp/card-lock.sh acquire pair01", res_locked.stdout)
            self.assertIn("--cpuset-cpus 0-7", res_locked.stdout)

    def test_dry_run_full_emits_structured_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "gate"
            json_out = work / "report.json"
            md_out = work / "report.md"
            multiline_parity = "echo line1\techo line2\necho line3"
            res = subprocess.run(
                [
                    "bash",
                    str(GPU_GATE),
                    "--dry-run",
                    "--suite",
                    "full",
                    "--build-dir",
                    "/tmp/mock-build",
                    "--home",
                    "/tmp/mock-home",
                    "--model",
                    "/tmp/m1.rad",
                    "--kda-model",
                    "/tmp/ling.rad",
                    "--cpuset-cpus",
                    "08-09",
                    "--parity-cmd",
                    multiline_parity,
                    "--work-dir",
                    str(work),
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], 1)
            self.assertEqual(data["mode"], "dry_run")
            self.assertEqual(data["suite"], "full")
            self.assertEqual(data["status"], "DRY_RUN")
            stage_names = [s["name"] for s in data["stages"]]
            self.assertEqual(
                stage_names,
                [
                    "ctest_gpu_full",
                    "chain_scalar_audit",
                    "spill_audit",
                    "plugin_smoke_docker",
                    "gpu_check_chaining_matrix",
                    "gpu_check_kda_fusion",
                    "plugin_parity_hook",
                ],
            )
            by_name = {s["name"]: s for s in data["stages"]}
            self.assertTrue(all(s["status"] == "DRY_RUN" for s in data["stages"]))
            self.assertIn("spill_audit_oot.py", by_name["spill_audit"]["command"])
            self.assertIn("--check-waterfall", by_name["spill_audit"]["command"])
            # Chaining matrix must be invoked with --skip-ctest-gpu (Stage 1 owns ctest -L gpu).
            self.assertIn("--skip-ctest-gpu", by_name["gpu_check_chaining_matrix"]["command"])
            # Multiline/tab parity commands must survive JSON serialization intact.
            self.assertEqual(by_name["plugin_parity_hook"]["command"], multiline_parity)

            md = md_out.read_text(encoding="utf-8")
            self.assertIn("# GPU Gate Report (`full`: DRY_RUN)", md)
            self.assertIn("| `ctest_gpu_full` | **DRY_RUN** |", md)
            self.assertIn("| `gpu_check_kda_fusion` | **DRY_RUN** |", md)
            for bad_ch in ("\u2014", "\u2013", "\u00b7", "\u2022", "\u2026"):
                self.assertNotIn(bad_ch, md)

    def test_invalid_arguments_rejected(self) -> None:
        bad_cases = [
            (["--dry-run", "--suite", "bogus"], "--suite must be"),
            (["--dry-run", "--tp", "3"], "--tp must be"),
            (["--dry-run", "--tp", "4", "--cards", "2,3"], "exceeds available cards"),
            (["--dry-run", "--port", "80"], "1024..65534"),
            (["--dry-run", "--diagnose-concurrency", ""], "integers in 1..8"),
            (["--dry-run", "--diagnose-concurrency", "1,"], "integers in 1..8"),
            (["--dry-run", "--diagnose-concurrency", "1,16"], "integers in 1..8"),
            (["--dry-run", "--cpuset-cpus", "0-15"], "1..12 cores"),
            (["--dry-run", "--cards", "badcard"], "unsupported --cards"),
            (["--dry-run", "--cards", "k01"], "unsupported --cards"),
            (["--dry-run", "--cards", "k23"], "unsupported --cards"),
            (["--dry-run", "--port", "19082", "--forbid-ports", "19081, 19082"], "forbidden port"),
            (["--dry-run", "--forbid-names", "prodsvc", "--home", "/srv/prodsvc"], "forbidden substring"),
            (["--dry-run", "--lock-cmd", "/tmp/lock.sh"], "--lock-names <csv> is required"),
            (["--work-dir", "/tmp/other", "--work-root", "/mnt/work/", "--dry-run"], "must be under"),
            (["--work-dir", "/mnt/work/../tmp/other", "--work-root", "/mnt/work", "--dry-run"], "must be under"),
        ]
        for args, err_substr in bad_cases:
            res = subprocess.run(
                ["bash", str(GPU_GATE), *args],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2, (args, res.stdout, res.stderr))
            self.assertIn(err_substr, res.stderr)

    def test_work_root_trailing_slash_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            work = root / "gate"
            res = subprocess.run(
                [
                    "bash",
                    str(GPU_GATE),
                    "--dry-run",
                    "--work-root",
                    f"{root}/",
                    "--work-dir",
                    str(work),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

    def test_live_mode_pass_and_fail_exit_codes_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mock_bin = tmp_path / "bin"
            mock_bin.mkdir()
            mock_ctest = mock_bin / "ctest"
            mock_ctest.write_text("#!/usr/bin/env bash\necho \"MOCK CTEST ARGS: $*\"\nexit 0\n", encoding="utf-8")
            mock_ctest.chmod(mock_ctest.stat().st_mode | stat.S_IXUSR)

            build_dir = tmp_path / "build"
            build_dir.mkdir()
            work_pass = tmp_path / "work-pass"
            env = dict(os.environ)
            env["PATH"] = f"{mock_bin}:{env.get('PATH', '')}"

            # 1. PASS path (mock ctest + passing parity hook, dedicated host mode without --lock-cmd)
            res_ok = subprocess.run(
                [
                    "bash",
                    str(GPU_GATE),
                    "--suite",
                    "quick",
                    "--build-dir",
                    str(build_dir),
                    "--work-dir",
                    str(work_pass),
                    "--parity-cmd",
                    "test \"$KTQ_GATE_SUITE\" = quick && echo parity-pass",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)
            self.assertIn("WARNING: --lock-cmd not set", res_ok.stderr)
            rep_ok = json.loads((work_pass / "gpu_gate_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_ok["status"], "PASS")
            self.assertEqual(rep_ok["config"]["cards"], "0")
            self.assertEqual(rep_ok["config"]["tp"], 1)
            self.assertIsNone(rep_ok["config"]["cpuset_cpus"])
            by_name = {s["name"]: s for s in rep_ok["stages"]}
            self.assertEqual(by_name["ctest_gpu_quick"]["status"], "PASS")
            self.assertIn("ctest --test-dir", by_name["ctest_gpu_quick"]["command"])
            self.assertEqual(by_name["plugin_parity_hook"]["status"], "PASS")
            self.assertIn("parity-pass", by_name["plugin_parity_hook"]["command"])

            # 2. Neutral --lock-cmd protocol (status / acquire / release in reverse order)
            lock_log = tmp_path / "lock.log"
            mock_lock = tmp_path / "card-lock.sh"
            mock_lock.write_text(
                f"#!/usr/bin/env bash\necho \"$*\" >> \"{lock_log}\"\nexit 0\n",
                encoding="utf-8",
            )
            mock_lock.chmod(mock_lock.stat().st_mode | stat.S_IXUSR)
            work_locked = tmp_path / "work-locked"
            res_locked = subprocess.run(
                [
                    "bash",
                    str(GPU_GATE),
                    "--suite",
                    "quick",
                    "--build-dir",
                    str(build_dir),
                    "--cards",
                    "0,1,2,3",
                    "--tp",
                    "4",
                    "--lock-cmd",
                    str(mock_lock),
                    "--lock-names",
                    "pair01,pair23",
                    "--work-dir",
                    str(work_locked),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_locked.returncode, 0, res_locked.stderr + res_locked.stdout)
            self.assertNotIn("WARNING: --lock-cmd not set", res_locked.stderr)
            lock_calls = lock_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lock_calls,
                [
                    "status",
                    "acquire pair01 gpu_gate_oot (quick)",
                    "acquire pair23 gpu_gate_oot (quick)",
                    "release pair23",
                    "release pair01",
                ],
            )

            # 3. FAIL path (failing parity hook returns exit code 1 and records FAIL in report)
            work_fail = tmp_path / "work-fail"
            res_fail = subprocess.run(
                [
                    "bash",
                    str(GPU_GATE),
                    "--suite",
                    "quick",
                    "--skip-ctest-gpu",
                    "--work-dir",
                    str(work_fail),
                    "--parity-cmd",
                    "exit 7",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_fail.returncode, 1, res_fail.stderr + res_fail.stdout)
            rep_fail = json.loads((work_fail / "gpu_gate_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_fail["status"], "FAIL")
            by_name_f = {s["name"]: s for s in rep_fail["stages"]}
            self.assertEqual(by_name_f["ctest_gpu_quick"]["status"], "SKIP")
            self.assertEqual(by_name_f["plugin_parity_hook"]["status"], "FAIL")
            self.assertEqual(by_name_f["plugin_parity_hook"]["exit_code"], 7)


if __name__ == "__main__":
    unittest.main()
