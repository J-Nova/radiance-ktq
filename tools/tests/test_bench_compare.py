#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for tools/bench_oot.py and tools/bench_compare.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_compare  # noqa: E402
import bench_oot  # noqa: E402

SAMPLE_TWOPASS_CSV = """\
shape,N,K,M,mode,us_median,us_min,tflops,rc,y_fnv
gate_up,10240,5120,1,f16,42.50,41.80,2.47,0,0x1234
gate_up,10240,5120,2048,a8,910.00,900.00,235.90,0,0x5678
"""

SAMPLE_MOE_STDOUT = """\
Hy4-flash TP2 width-shard (gu K3.0 / dn K4.0) | gu K3 dn K4 | E=512 k=16 [gu 1536x512, dn 512x768] h_rot=1 limit=10.0
   M  rows live |   ch0_gu   ch0_dn ch0_pair ch0_tok/s |   ch1_gu   ch1_dn ch1_pair ch1_tok/s
   1    16   16 |     45.2     38.1     83.3     12005 |     40.1     34.0     74.1     13495
 256  4096  511 |    610.0    520.0   1130.0    226549 |      n/a      n/a      n/a       n/a
"""


class TestBenchOotAndCompare(unittest.TestCase):
    def test_parse_bench_twopass_csv_and_moe_stdout(self) -> None:
        dense = bench_oot.parse_bench_twopass_csv(SAMPLE_TWOPASS_CSV, rate="4", codebook="mad")
        self.assertEqual(len(dense), 2)
        self.assertEqual(dense[0]["shape"], "gate_up")
        self.assertEqual(dense[0]["M"], 1)
        self.assertAlmostEqual(dense[0]["us_median"], 42.5)
        self.assertEqual(dense[1]["mode"], "a8")

        moe = bench_oot.parse_test_moe_bench_stdout(SAMPLE_MOE_STDOUT, moe_mode="auto")
        self.assertEqual(len(moe), 2)
        self.assertEqual(moe[0]["shape"], "Hy4-flash TP2 width-shard (gu K3.0 / dn K4.0)")
        self.assertEqual(moe[0]["M"], 1)
        self.assertAlmostEqual(moe[0]["ch1_pair_us"], 74.1)
        self.assertEqual(moe[1]["M"], 256)
        self.assertIsNone(moe[1]["ch1_pair_us"])
        self.assertAlmostEqual(moe[1]["ch0_pair_us"], 1130.0)

    def test_extract_serving_metrics_radiance_v250_schema(self) -> None:
        v250_diag = {
            "concurrency": [
                {"streams": 1, "summary": {"requests.aggregate_tok_s": {"median": 369.066}}},
                {"streams": 8, "summary": {"requests.aggregate_tok_s": {"median": 1245.5}}},
            ],
            "prefill": [
                {"requested_tokens": 1024, "summary": {"requests.prefill_tok_s.p50": {"median": 11714.5}}},
                {"requested_tokens": 4096, "summary": {"requests.prefill_tok_s.p50": {"median": 14820.2}}},
            ],
            "parity": {"compared": 23, "identical": 23, "differing": [], "missing": []},
        }
        m = bench_oot.extract_serving_metrics(v250_diag)
        self.assertAlmostEqual(m["c1_tok_s"], 369.066)
        self.assertAlmostEqual(m["c8_tok_s"], 1245.5)
        self.assertAlmostEqual(m["prefill"]["4096"], 14820.2)
        self.assertIs(m["greedy_match"], True)

    def test_bench_oot_dry_run_and_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m_out = Path(tmp) / "micro.json"
            s_out = Path(tmp) / "serving.json"

            rm = subprocess.run(
                [sys.executable, "-B", str(TOOLS_DIR / "bench_oot.py"), "micro", "--dry-run", "--out", str(m_out)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rm.returncode, 0, rm.stderr + rm.stdout)
            mdata = json.loads(m_out.read_text(encoding="utf-8"))
            self.assertEqual(mdata["schema_version"], 1)
            self.assertEqual(mdata["kind"], "micro")
            self.assertEqual(mdata["mode"], "dry_run")

            rs = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(TOOLS_DIR / "bench_oot.py"),
                    "serving",
                    "--dry-run",
                    "--concurrency",
                    "1,8",
                    "--kld-ref",
                    "/tmp/ref",
                    "--out",
                    str(s_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rs.returncode, 0, rs.stderr + rs.stdout)
            sdata = json.loads(s_out.read_text(encoding="utf-8"))
            self.assertEqual(sdata["schema_version"], 1)
            self.assertEqual(sdata["kind"], "serving")
            self.assertEqual(sdata["config"]["concurrency"], [1, 8])

            # Reject concurrency > 8, max-num-seqs > 8, and cpuset > 12 cores.
            for bad_args in (
                ["serving", "--dry-run", "--concurrency", "1,16"],
                ["serving", "--dry-run", "--max-num-seqs", "16"],
                ["micro", "--dry-run", "--cpuset-cpus", "0-15"],
            ):
                rb = subprocess.run(
                    [sys.executable, "-B", str(TOOLS_DIR / "bench_oot.py"), *bad_args],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(rb.returncode, 2, (bad_args, rb.stdout, rb.stderr))

    def test_serving_ingest_normalizes_diagnose_kl_and_exact_rad_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fake_rad = t / "model-ktq.rad"
            fake_rad.write_bytes(b"\x00" * 1048576)  # exact 1 MiB
            diag_json = t / "diagnose.json"
            diag_json.write_text(
                json.dumps(
                    {
                        "concurrency": {"1": {"tok_s": 148.5}, "8": {"tok_s": 412.0}},
                        "prefill": {"8192": {"tok_s": 2850.0}},
                        "greedy_match": True,
                    }
                ),
                encoding="utf-8",
            )
            kl_json = t / "kl.json"
            kl_json.write_text(
                json.dumps(
                    {
                        "summary": {
                            "mean": 0.0142,
                            "median": 0.0081,
                            "p99": 0.1450,
                            "p99.9": 0.4120,
                            "max": 1.2300,
                            "top1": 0.9625,
                            "ppl_ratio": 1.0112,
                            "n_docs": 642,
                            "n_tokens": 737597,
                        }
                    }
                ),
                encoding="utf-8",
            )
            out_json = t / "normalized.json"
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(TOOLS_DIR / "bench_oot.py"),
                    "serving",
                    "--model",
                    str(fake_rad),
                    "--diagnose-json",
                    str(diag_json),
                    "--kl-json",
                    str(kl_json),
                    "--out",
                    str(out_json),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["model"]["rad_bytes"], 1048576)
            self.assertAlmostEqual(rep["model"]["rad_gib"], 1048576 / (1024 ** 3), places=4)
            self.assertAlmostEqual(rep["serving"]["c1_tok_s"], 148.5)
            self.assertAlmostEqual(rep["serving"]["c8_tok_s"], 412.0)
            self.assertAlmostEqual(rep["serving"]["pp8k_tok_s"], 2850.0)
            self.assertTrue(rep["serving"]["greedy_match"])
            self.assertAlmostEqual(rep["kl"]["mean"], 0.0142)
            self.assertAlmostEqual(rep["kl"]["p99_9"], 0.4120)
            self.assertAlmostEqual(rep["kl"]["top1_pct"], 96.25)
            self.assertAlmostEqual(rep["kl"]["ppl_ratio"], 1.0112)

    def test_compare_micro_pass_and_regression(self) -> None:
        base = {
            "schema_version": 1,
            "kind": "micro",
            "label": "base",
            "dense_rows": bench_oot.parse_bench_twopass_csv(SAMPLE_TWOPASS_CSV, rate="4"),
            "moe_rows": bench_oot.parse_test_moe_bench_stdout(SAMPLE_MOE_STDOUT),
        }
        cand_fast = json.loads(json.dumps(base))
        cand_fast["label"] = "cand-fast"
        cand_fast["dense_rows"][0]["us_median"] = 38.0  # faster (-10.6%)
        cand_fast["moe_rows"][0]["ch1_pair_us"] = 70.0  # faster (-5.5%)

        diff_ok = bench_compare.compare_reports(base, cand_fast, max_speed_regress_pct=3.0)
        self.assertEqual(diff_ok["status"], "PASS")
        self.assertEqual(diff_ok["regressions"], [])
        md_ok = bench_compare.render_markdown(diff_ok)
        self.assertIn("**FASTER**", md_ok)
        for bad_ch in ("\u2014", "\u2013", "\u00b7", "\u2022", "\u2026"):
            self.assertNotIn(bad_ch, md_ok)

        cand_slow = json.loads(json.dumps(base))
        cand_slow["label"] = "cand-slow"
        cand_slow["moe_rows"][0]["ch1_pair_us"] = 82.0  # +10.66% slower -> REGRESS
        diff_bad = bench_compare.compare_reports(base, cand_slow, max_speed_regress_pct=3.0)
        self.assertEqual(diff_bad["status"], "REGRESSION")
        self.assertEqual(len(diff_bad["regressions"]), 1)
        self.assertIn("REGRESS", bench_compare.render_markdown(diff_bad))

    def test_compare_serving_kl_thresholds_and_cli_exit_codes(self) -> None:
        base = {
            "schema_version": 1,
            "kind": "serving",
            "label": "main",
            "model": {"path": "m.rad", "rad_bytes": 21474836480, "rad_gib": 20.0},
            "serving": {"c1_tok_s": 140.0, "c8_tok_s": 400.0, "pp8k_tok_s": 2500.0, "greedy_match": True},
            "kl": {
                "mean": 0.0150,
                "median": 0.0080,
                "p99": 0.1500,
                "p99_9": 0.4200,
                "max": 1.1000,
                "top1_pct": 96.50,
                "ppl_ratio": 1.0120,
            },
        }
        cand_bad = json.loads(json.dumps(base))
        cand_bad["label"] = "pr-regress"
        cand_bad["serving"]["c8_tok_s"] = 360.0       # -10% speed regression
        cand_bad["serving"]["greedy_match"] = False   # parity failure
        cand_bad["kl"]["mean"] = 0.0165               # +10% KL drift
        cand_bad["kl"]["top1_pct"] = 95.80            # -0.70 pp drop

        with tempfile.TemporaryDirectory() as tmp:
            bp = Path(tmp) / "base.json"
            cp = Path(tmp) / "cand.json"
            md_out = Path(tmp) / "diff.md"
            j_out = Path(tmp) / "diff.json"
            bp.write_text(json.dumps(base), encoding="utf-8")
            cp.write_text(json.dumps(cand_bad), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(TOOLS_DIR / "bench_compare.py"),
                    "--baseline",
                    str(bp),
                    "--candidate",
                    str(cp),
                    "--md-out",
                    str(md_out),
                    "--json-out",
                    str(j_out),
                    "--fail-on-regress",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
            diff = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertEqual(diff["status"], "REGRESSION")
            self.assertGreaterEqual(len(diff["regressions"]), 4)

            md = md_out.read_text(encoding="utf-8")
            for required_col in ("decode c1", "decode c8", "prefill pp8k", "KL mean", "KL median", "KL p99", "KL p99.9", "KL max", "top-1 agree (%)", "PPL ratio", "on-disk .rad"):
                self.assertIn(required_col, md)
            for bad_ch in ("\u2014", "\u2013", "\u00b7", "\u2022", "\u2026"):
                self.assertNotIn(bad_ch, md)

    def test_compare_rejects_bad_schema_and_kind_mismatch(self) -> None:
        good_m = {"schema_version": 1, "kind": "micro", "dense_rows": [], "moe_rows": []}
        good_s = {"schema_version": 1, "kind": "serving", "serving": {}}
        bad_sv = {"schema_version": 99, "kind": "micro"}
        with self.assertRaises(ValueError):
            bench_compare.compare_reports(good_m, good_s)
        with self.assertRaises(ValueError):
            bench_compare.compare_reports(bad_sv, good_m)


if __name__ == "__main__":
    unittest.main()
