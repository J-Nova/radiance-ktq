#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 keptn42
"""CPU unit tests for tools/pp2_proxy.py (health, /v1/models, non-streaming and SSE dual-stage fan-out)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pp2_proxy  # noqa: E402


def _start_mock_stage(role: str, log: list[dict], healthy_box: list[bool]):
    class MockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                code = 200 if healthy_box[0] else 503
                body = json.dumps({"role": role, "ok": healthy_box[0]}).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": f"demo-{role}"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            data = json.loads(raw.decode("utf-8")) if raw else {}
            log.append({"role": role, "path": self.path, "body": data})

            if data.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for tok in ("hello", " world"):
                    chunk = f'data: {{"role":"{role}","token":"{tok}"}}\n\n'.encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            reply = json.dumps({"role": role, "echo": data.get("prompt", "")}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(reply)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


class TestPp2Proxy(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_quiet = os.environ.get("PP2_PROXY_QUIET")
        os.environ["PP2_PROXY_QUIET"] = "1"
        self.s0_log: list[dict] = []
        self.s1_log: list[dict] = []
        self.s0_healthy = [True]
        self.s1_healthy = [True]
        self.s0, _ = _start_mock_stage("stage0", self.s0_log, self.s0_healthy)
        self.s1, _ = _start_mock_stage("stage1", self.s1_log, self.s1_healthy)
        self.proxy = pp2_proxy.PP2ProxyServer(
            ("127.0.0.1", 0),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{self.s0.server_port}"),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{self.s1.server_port}"),
            timeout=10.0,
            backlog=128,
        )
        self.proxy_th = threading.Thread(target=self.proxy.serve_forever, daemon=True)
        self.proxy_th.start()
        self.base = f"http://127.0.0.1:{self.proxy.server_port}"

    def tearDown(self) -> None:
        self.proxy.shutdown()
        self.proxy.server_close()
        self.s0.shutdown()
        self.s0.server_close()
        self.s1.shutdown()
        self.s1.server_close()
        if self._prev_quiet is None:
            os.environ.pop("PP2_PROXY_QUIET", None)
        else:
            os.environ["PP2_PROXY_QUIET"] = self._prev_quiet

    def test_dry_run_cli_and_backlog_floor(self) -> None:
        self.assertGreaterEqual(self.proxy.request_queue_size, 128)
        res = subprocess.run(
            [sys.executable, "-B", str(TOOLS_DIR / "pp2_proxy.py"), "--dry-run", "--backlog", "16"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("backlog=128", res.stdout)

    def test_health_and_models(self) -> None:
        with urlopen(f"{self.base}/health", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(body["status"], "ok")

        # Stage 0 unhealthy -> proxy /health must return 503.
        self.s0_healthy[0] = False
        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{self.base}/health", timeout=5)
        self.assertEqual(ctx.exception.code, 503)
        self.s0_healthy[0] = True

        with urlopen(f"{self.base}/v1/models", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            models = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(models["data"][0]["id"], "demo-stage1")

    def test_non_streaming_post_fans_out_to_both_stages_and_returns_stage1(self) -> None:
        payload = json.dumps({"prompt": "hi", "stream": False}).encode("utf-8")
        req = Request(
            f"{self.base}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["role"], "stage1")
            self.assertEqual(data["echo"], "hi")
        self.assertEqual(len(self.s0_log), 1)
        self.assertEqual(len(self.s1_log), 1)
        self.assertEqual(self.s0_log[0]["body"], {"prompt": "hi", "stream": False})

    def test_sse_streaming_post_streams_stage1_and_drains_stage0(self) -> None:
        payload = json.dumps({"prompt": "stream-me", "stream": True}).encode("utf-8")
        req = Request(
            f"{self.base}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw = resp.read().decode("utf-8")
            self.assertIn('"role":"stage1"', raw)
            self.assertIn("data: [DONE]", raw)
        self.assertEqual(len(self.s0_log), 1)
        self.assertEqual(len(self.s1_log), 1)


if __name__ == "__main__":
    unittest.main()
