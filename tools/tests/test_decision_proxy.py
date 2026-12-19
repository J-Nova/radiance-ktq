#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""Unit tests for tools/decision_proxy.py."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import unittest
import urllib.error
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import decision_proxy as dp


class DecisionProxyUnitTest(unittest.TestCase):
    def test_dry_run_cli(self) -> None:
        rc = dp.main(["--dry-run", "--backend", "http://127.0.0.1:8080", "--listen", "127.0.0.1:8090"])
        self.assertEqual(rc, 0)

    def test_render_prompt_and_softmax_math(self) -> None:
        cfg = dp.load_decision_config(None)
        qtype, opts, meanings, labels = dp.normalize_options(
            {"type": "noul", "instructions": "Is the service down?"}, cfg
        )
        self.assertEqual(qtype, "noul")
        self.assertEqual(opts, ["false", "true"])
        self.assertEqual(labels, ["A", "B"])
        self.assertEqual(len(meanings), 2)

        prompt = dp.render_decision_prompt(
            "All nodes returned HTTP 503.",
            {"instructions": "Is the service down?"},
            opts,
            labels,
            meanings=meanings,
        )
        self.assertIn("<|im_start|>system\n", prompt)
        self.assertIn('{"state": "All nodes returned HTTP 503."<SPECIAL_101>, "question": "Is the service down?"', prompt)
        self.assertIn('"code": "A", "label": "false"', prompt)
        self.assertIn('"code": "B", "label": "true"', prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think></think><SPECIAL_100>"))

        # NVIDIA official `criteria` format for choice and score.
        cq, copts, cmean, clab = dp.normalize_options(
            {
                "type": "choice",
                "instructions": "Route ticket",
                "criteria": {"billing": "Invoices", "ops": "Outages"},
            },
            cfg,
        )
        self.assertEqual((cq, copts, cmean, clab), ("choice", ["billing", "ops"], ["Invoices", "Outages"], ["A", "B"]))

        sq, sopts, smean, slab = dp.normalize_options(
            {
                "type": "score",
                "instructions": "Severity",
                "criteria": ["none", "low", "critical"],
            },
            cfg,
        )
        self.assertEqual((sq, sopts, smean, slab), ("score", ["0", "1", "2"], ["none", "low", "critical"], ["A", "B", "C"]))

        probs = dp.score_labels({"A": math.log(0.1), "B": math.log(0.9)}, ["A", "B"], temperature=1.0)
        self.assertAlmostEqual(probs[0], 0.1, places=6)
        self.assertAlmostEqual(probs[1], 0.9, places=6)

        ans = dp.build_answer("noul", opts, probs)
        self.assertAlmostEqual(ans["noul"], 0.9, places=6)
        self.assertAlmostEqual(ans["confidence"], 0.9, places=6)

    def test_http_end_to_end_systemone_and_decisions(self) -> None:
        seen_payloads: list[dict] = []

        class FakeBackend(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_payloads.append(req)
                prompt = req["prompt"]
                if "Urgent?" in prompt:
                    top = {"B": -0.05, "A": -3.0}
                    txt = "B"
                elif "Route model?" in prompt:
                    top = {"A": -2.5, "B": -0.1, "C": -3.5}
                    txt = "B"
                else:
                    top = {"A": -4.0, "B": -1.0, "C": -0.2}
                    txt = "C"
                resp = {
                    "id": "cmpl-test",
                    "choices": [
                        {
                            "text": txt,
                            "logprobs": {
                                "tokens": [txt],
                                "token_logprobs": [top[txt]],
                                "top_logprobs": [top],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        backend = ThreadingHTTPServer(("127.0.0.1", 0), FakeBackend)
        bport = backend.server_address[1]
        t_back = threading.Thread(target=backend.serve_forever, daemon=True)
        t_back.start()

        client = dp.DecisionProxyClient(
            backend_url=f"http://127.0.0.1:{bport}",
            default_model="nemotron35-decision-8b-ktq",
            decision_cfg=dp.load_decision_config(None),
            max_logprobs=20,
            workers=2,
        )
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), dp.make_handler(client))
        pport = proxy.server_address[1]
        t_proxy = threading.Thread(target=proxy.serve_forever, daemon=True)
        t_proxy.start()

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{pport}/health", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(json.loads(r.read().decode())["status"], "ok")

            req_body = {
                "state": {"incident": "db unreachable", "users": 5000},
                "questions": {
                    "urgent": {"type": "noul", "instructions": "Urgent?"},
                    "route": {
                        "type": "choice",
                        "instructions": "Route model?",
                        "options": ["small", "medium", "large"],
                    },
                    "severity": {
                        "type": "score",
                        "instructions": "Rate severity",
                        "options": ["low", "med", "high"],
                    },
                },
            }
            for route in ("/v1/systemone", "/v1/decisions"):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{pport}{route}",
                    data=json.dumps(req_body).encode("utf-8"),
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    out = json.loads(r.read().decode("utf-8"))
                self.assertEqual(out["model"], "nemotron35-decision-8b-ktq")
                self.assertGreater(out["answers"]["urgent"]["noul"], 0.9)
                self.assertEqual(out["answers"]["route"]["choice"], "medium")
                self.assertEqual(out["answers"]["route"]["choice_index"], 1)
                self.assertEqual(out["answers"]["severity"]["selected_level"], 2)
                self.assertGreater(out["answers"]["severity"]["score"], 1.5)
                self.assertEqual(out["usage"]["prompt_tokens"], 120)
                self.assertEqual(out["usage"]["completion_tokens"], 3)

            # Verify every backend request used max_tokens=1 and temperature=0.0.
            self.assertEqual(len(seen_payloads), 6)
            for p in seen_payloads:
                self.assertEqual(p["max_tokens"], 1)
                self.assertEqual(p["temperature"], 0.0)
                self.assertGreaterEqual(p["logprobs"], 2)

            # Invalid request returns HTTP 400.
            bad = urllib.request.Request(
                f"http://127.0.0.1:{pport}/v1/systemone",
                data=json.dumps({"state": "x", "questions": {}}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad, timeout=5)
            self.assertEqual(ctx.exception.code, 400)

            # Non-object question spec with workers > 1 also returns HTTP 400 (not 502).
            bad_qspec = urllib.request.Request(
                f"http://127.0.0.1:{pport}/v1/systemone",
                data=json.dumps({"state": "x", "questions": {"q1": "not-an-obj", "q2": "also-bad"}}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(bad_qspec, timeout=5)
            self.assertEqual(ctx2.exception.code, 400)
        finally:
            proxy.shutdown()
            proxy.server_close()
            backend.shutdown()
            backend.server_close()


if __name__ == "__main__":
    unittest.main()
