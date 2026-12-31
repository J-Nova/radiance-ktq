#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for tools/verify_oot.sh (--skip-isolated, ccache auto-detection, JOBS)."""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFY_OOT = REPO_ROOT / "tools" / "verify_oot.sh"

HOST_PLUGINS = [
    "quantizers/ktqquant.so",
    "architectures/qwen35_ktq.so",
    "architectures/qwen4_ktq.so",
    "architectures/gemma4_ktq.so",
    "architectures/bailing_ktq.so",
    "architectures/nemotronh_ktq.so",
    "architectures/nemotron35_embed_ktq.so",
    "architectures/nemotron35_decision_ktq.so",
    "architectures/hyv4flash_ktq.so",
    "architectures/ricursive_ktq.so",
    "architectures/deepseek41_ktq.so",
    "architectures/museglimmer_ktq.so",
    "architectures/nemochonk_ktq.so",
]


def _make_exec(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _exec_tempdir() -> str | None:
    """Return a temp base directory that permits executing stub scripts (handles noexec TMPDIR=/dev/shm)."""
    for cand in (tempfile.gettempdir(), "/tmp"):
        if not cand or not os.path.isdir(cand):
            continue
        try:
            with tempfile.TemporaryDirectory(dir=cand) as probe:
                sh = Path(probe) / "probe.sh"
                _make_exec(sh, "#!/usr/bin/env bash\nexit 0\n")
                res = subprocess.run([str(sh)], capture_output=True, check=False)
                if res.returncode == 0:
                    return cand
        except OSError:
            continue
    return None


class TestVerifyOot(unittest.TestCase):
    def _run_verify(self, args: list[str], *, with_ccache: bool, env_extra: dict[str, str] | None = None):
        with tempfile.TemporaryDirectory(dir=_exec_tempdir()) as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            prefix = root / "sdk"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "share" / "radiance" / "kernels").mkdir(parents=True)
            (prefix / "share" / "radiance" / "quantizers").mkdir(parents=True)
            work = root / "work"
            log_file = root / "cmake.log"

            # Stub cmake that records every invocation and populates fake installed plugins on --install.
            plugins_str = " ".join(HOST_PLUGINS)
            _make_exec(
                bin_dir / "cmake",
                f"""#!/usr/bin/env bash
set -euo pipefail
printf 'CMAKE:%s\\n' "$*" >> "{log_file}"
if [ "${{1:-}}" = "-S" ]; then
  bdir=""
  home_out=""
  for a in "$@"; do
    case "$a" in
      -DRAD_PLUGIN_INSTALL_HOME=*) home_out="${{a#-DRAD_PLUGIN_INSTALL_HOME=}}" ;;
    esac
  done
  while [ "$#" -gt 0 ]; do
    if [ "$1" = "-B" ]; then bdir="$2"; shift 2; continue; fi
    shift
  done
  mkdir -p "$bdir"
  printf '%s\\n' "$home_out" > "$bdir/.home_out"
elif [ "${{1:-}}" = "--install" ]; then
  bdir="$2"
  home_out="$(cat "$bdir/.home_out")"
  for rel in {plugins_str}; do
    mkdir -p "$home_out/$(dirname "$rel")"
    printf 'ELF' > "$home_out/$rel"
  done
fi
""",
            )
            _make_exec(
                bin_dir / "ctest",
                f"""#!/usr/bin/env bash
set -euo pipefail
printf 'CTEST:%s\\n' "$*" >> "{log_file}"
""",
            )
            if with_ccache:
                _make_exec(
                    bin_dir / "ccache",
                    """#!/usr/bin/env bash
exit 0
""",
                )
            _make_exec(
                prefix / "bin" / "rad-info",
                """#!/usr/bin/env bash
echo "rad-info stub OK"
""",
            )

            # Build isolated PATH so host ccache (if any) cannot leak into with_ccache=False tests.
            clean_path = f"{bin_dir}:/usr/bin:/bin"
            if not with_ccache:
                # Filter out any system directory that has ccache by shadowing PATH with a shim dir.
                shim_dir = root / "sysbin"
                shim_dir.mkdir()
                for tool in ("bash", "mkdir", "rm", "cp", "grep", "tee", "head", "dirname", "basename", "nproc", "python3", "cat", "printf"):
                    for cand in ("/usr/bin", "/bin"):
                        src = Path(cand) / tool
                        if src.exists():
                            (shim_dir / tool).symlink_to(src)
                            break
                clean_path = f"{bin_dir}:{shim_dir}"

            env = os.environ.copy()
            env["PATH"] = clean_path
            env.pop("VERIFY_OOT_SKIP_ISOLATED", None)
            env.pop("VERIFY_OOT_NO_CCACHE", None)
            env.pop("JOBS", None)
            if env_extra:
                env.update(env_extra)

            cmd = ["bash", str(VERIFY_OOT)] + [
                a.replace("{PREFIX}", str(prefix)).replace("{WORK}", str(work)) for a in args
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
            log_lines = log_file.read_text(encoding="utf-8").splitlines() if log_file.exists() else []
            return res, log_lines

    def test_skip_isolated_skips_step_6_and_enables_ccache(self) -> None:
        res, logs = self._run_verify(
            ["--skip-isolated", "{PREFIX}", "{WORK}", "-DKTQ_BUILD_HIP=OFF"],
            with_ccache=True,
            env_extra={"JOBS": "8"},
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("skipped: --skip-isolated", res.stdout)
        self.assertIn("ccache: enabled", res.stdout)
        configures = [l for l in logs if l.startswith("CMAKE:-S ")]
        self.assertEqual(len(configures), 1, configures)
        self.assertIn("-DCMAKE_C_COMPILER_LAUNCHER=", configures[0])
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=", configures[0])
        self.assertIn("-DCMAKE_HIP_COMPILER_LAUNCHER=", configures[0])
        self.assertTrue(any("only-" in l for l in logs) is False)

    def test_skip_isolated_accepted_after_positionals(self) -> None:
        res, logs = self._run_verify(
            ["{PREFIX}", "{WORK}", "--skip-isolated", "-DKTQ_BUILD_HIP=OFF"],
            with_ccache=False,
            env_extra={"JOBS": "4"},
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("ccache: not found on PATH", res.stdout)
        configures = [l for l in logs if l.startswith("CMAKE:-S ")]
        self.assertEqual(len(configures), 1, configures)
        self.assertNotIn("COMPILER_LAUNCHER", configures[0])

    def test_full_mode_runs_all_isolated_builds_with_ccache(self) -> None:
        res, logs = self._run_verify(
            ["{PREFIX}", "{WORK}", "-DKTQ_BUILD_HIP=OFF"],
            with_ccache=True,
            env_extra={"JOBS": "6"},
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        configures = [l for l in logs if l.startswith("CMAKE:-S ")]
        # 1 full build + 17 isolated per-plugin builds.
        self.assertEqual(len(configures), 18, configures)
        for cfg in configures:
            self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=", cfg)
            self.assertIn("-DCMAKE_HIP_COMPILER_LAUNCHER=", cfg)

    def test_no_ccache_disables_launchers_even_when_present(self) -> None:
        res, logs = self._run_verify(
            ["--skip-isolated", "--no-ccache", "{PREFIX}", "{WORK}", "-DKTQ_BUILD_HIP=OFF"],
            with_ccache=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("ccache: disabled (--no-ccache)", res.stdout)
        configures = [l for l in logs if l.startswith("CMAKE:-S ")]
        self.assertEqual(len(configures), 1)
        self.assertNotIn("COMPILER_LAUNCHER", configures[0])

    def test_explicit_launcher_is_preserved(self) -> None:
        res, logs = self._run_verify(
            [
                "--skip-isolated",
                "{PREFIX}",
                "{WORK}",
                "-DKTQ_BUILD_HIP=OFF",
                "-DCMAKE_HIP_COMPILER_LAUNCHER=/custom/sccache",
            ],
            with_ccache=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        configures = [l for l in logs if l.startswith("CMAKE:-S ")]
        self.assertEqual(len(configures), 1)
        self.assertEqual(configures[0].count("CMAKE_HIP_COMPILER_LAUNCHER="), 1)
        self.assertIn("-DCMAKE_HIP_COMPILER_LAUNCHER=/custom/sccache", configures[0])
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=", configures[0])

    def test_invalid_jobs_exits_2(self) -> None:
        res, _ = self._run_verify(
            ["--skip-isolated", "{PREFIX}", "{WORK}"],
            with_ccache=False,
            env_extra={"JOBS": "0"},
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("JOBS must be a positive integer", res.stderr)


if __name__ == "__main__":
    unittest.main()
