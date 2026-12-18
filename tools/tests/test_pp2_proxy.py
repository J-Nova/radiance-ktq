#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""CPU unit tests for tools/pp2_proxy.py (health, /v1/models, non-streaming and SSE dual-stage fan-out)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import subprocess
import sys
import threading
import time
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
                n_chunks = int(data.get("chunks", 2))
                delay = float(data.get("delay_s", 0.0))
                tokens = ("hello", " world") if n_chunks == 2 else tuple(f"t{i}" for i in range(n_chunks))
                for tok in tokens:
                    chunk = f'data: {{"role":"{role}","token":"{tok}"}}\n\n'.encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if delay > 0:
                        time.sleep(delay)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                log[-1]["completed"] = True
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

    def test_sse_client_hangup_drains_both_stages_to_eof(self) -> None:
        # Simulate a streaming client hanging up after the first SSE chunk:
        # pp2_proxy must continue draining both Stage 0 and Stage 1 to [DONE]
        # so neither stage experiences an asymmetric mid-stream cancellation.
        payload = json.dumps({"prompt": "hangup-test", "stream": True, "chunks": 8, "delay_s": 0.02}).encode("utf-8")
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
            + payload
        )
        sock = socket.create_connection(("127.0.0.1", self.proxy.server_port), timeout=5)
        try:
            sock.sendall(raw_req)
            buf = b""
            while b'"token":"t0"' not in buf:
                piece = sock.recv(1024)
                if not piece:
                    break
                buf += piece
            self.assertIn(b"200", buf.splitlines()[0])
            self.assertIn(b'"token":"t0"', buf)
        finally:
            sock.close()

        # Wait up to 2s for proxy background drain of Stage 0 and Stage 1 to finish.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if (
                len(self.s0_log) == 1
                and self.s0_log[0].get("completed")
                and len(self.s1_log) == 1
                and self.s1_log[0].get("completed")
            ):
                break
            time.sleep(0.02)

        self.assertTrue(self.s0_log[0].get("completed"), "Stage 0 was not drained to EOF on client hang-up")
        self.assertTrue(self.s1_log[0].get("completed"), "Stage 1 was not drained to EOF on client hang-up")

        # Subsequent request must still succeed immediately with 200 OK.
        follow = json.dumps({"prompt": "after-hangup", "stream": False}).encode("utf-8")
        req2 = Request(
            f"{self.base}/v1/chat/completions",
            data=follow,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req2, timeout=5) as resp2:
            self.assertEqual(resp2.status, 200)
            data2 = json.loads(resp2.read().decode("utf-8"))
            self.assertEqual(data2["echo"], "after-hangup")

    def test_unreachable_stage_returns_502_without_admitting_peer_stage(self) -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
        probe.close()

        # Stage 1 unreachable: proxy must return 502 immediately without sending POST to Stage 0.
        proxy_s1_down = pp2_proxy.PP2ProxyServer(
            ("127.0.0.1", 0),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{self.s0.server_port}"),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{dead_port}"),
            timeout=2.0,
            backlog=128,
        )
        th1 = threading.Thread(target=proxy_s1_down.serve_forever, daemon=True)
        th1.start()
        try:
            payload = json.dumps({"prompt": "s1-down", "stream": False}).encode("utf-8")
            req = Request(
                f"http://127.0.0.1:{proxy_s1_down.server_port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 502)
            err_body = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertEqual(err_body["error"]["type"], "proxy_error")
            self.assertEqual(len(self.s0_log), 0)
        finally:
            proxy_s1_down.shutdown()
            proxy_s1_down.server_close()

        # Stage 0 unreachable: proxy must return 502 immediately without sending POST to Stage 1.
        proxy_s0_down = pp2_proxy.PP2ProxyServer(
            ("127.0.0.1", 0),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{dead_port}"),
            pp2_proxy.StageTarget(f"http://127.0.0.1:{self.s1.server_port}"),
            timeout=2.0,
            backlog=128,
        )
        th0 = threading.Thread(target=proxy_s0_down.serve_forever, daemon=True)
        th0.start()
        try:
            payload = json.dumps({"prompt": "s0-down", "stream": False}).encode("utf-8")
            req = Request(
                f"http://127.0.0.1:{proxy_s0_down.server_port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 502)
            self.assertEqual(len(self.s1_log), 0)
        finally:
            proxy_s0_down.shutdown()
            proxy_s0_down.server_close()


if __name__ == "__main__":
    unittest.main()
