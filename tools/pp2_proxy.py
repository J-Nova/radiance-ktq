#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
"""pp2_proxy.py -- dual-stage OpenAI-compatible HTTP proxy for experimental PP2xTP2 serving.

Forwards every inference POST request concurrently to Stage 0 (0/2) and Stage 1 (1/2),
drains Stage 0 cleanly in a background thread so PipeRelay stays synchronized, and
streams or returns Stage 1's response to the client.
"""

from __future__ import annotations

import argparse
from http.client import HTTPConnection, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
from urllib.parse import urlsplit

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})


class StageTarget:
    """Parsed HTTP(S) backend stage endpoint."""

    def __init__(self, url: str) -> None:
        parsed = urlsplit(url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"invalid stage URL: {url!r}")
        self.url = url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")

    def connect(self, timeout: float) -> HTTPConnection:
        if self.scheme == "https":
            return HTTPSConnection(self.host, self.port, timeout=timeout)
        return HTTPConnection(self.host, self.port, timeout=timeout)

    def full_path(self, req_path: str) -> str:
        if not self.base_path:
            return req_path
        if req_path.startswith("/"):
            return self.base_path + req_path
        return f"{self.base_path}/{req_path}"


def _filter_request_headers(headers) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in HOP_BY_HOP_HEADERS:
            continue
        out[k] = v
    return out


def _read_request_body(handler: BaseHTTPRequestHandler) -> bytes:
    te = (handler.headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            line = handler.rfile.readline()
            if not line:
                break
            size_hex = line.split(b";", 1)[0].strip()
            if not size_hex:
                continue
            size = int(size_hex, 16)
            if size == 0:
                while True:
                    trailer = handler.rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            chunks.append(handler.rfile.read(size))
            handler.rfile.read(2)  # trailing CRLF
        return b"".join(chunks)

    raw_len = handler.headers.get("Content-Length")
    if not raw_len:
        return b""
    length = int(raw_len)
    if length <= 0:
        return b""
    return handler.rfile.read(length)


def _probe_stage_health(target: StageTarget, timeout: float = 5.0) -> tuple[bool, str]:
    conn: HTTPConnection | None = None
    try:
        conn = target.connect(timeout=timeout)
        conn.request("GET", target.full_path("/health"))
        resp = conn.getresponse()
        resp.read()
        ok = 200 <= resp.status < 300
        return ok, f"http_{resp.status}"
    except OSError as exc:
        return False, str(exc)
    finally:
        if conn is not None:
            conn.close()


def _drain_stage0(
    conn: HTTPConnection,
    target: StageTarget,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
    result_box: dict,
) -> None:
    try:
        conn.request(method, target.full_path(path), body=body, headers=headers)
        resp = conn.getresponse()
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
        result_box["status"] = resp.status
    except Exception as exc:  # noqa: BLE001
        result_box["error"] = str(exc)
    finally:
        conn.close()


class PP2ProxyServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server with configurable listen backlog (>= 128 for c=32)."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        stage0: StageTarget,
        stage1: StageTarget,
        *,
        timeout: float = 600.0,
        backlog: int = 128,
    ) -> None:
        self.request_queue_size = max(128, int(backlog))
        self.stage0 = stage0
        self.stage1 = stage1
        self.stage_timeout = float(timeout)
        super().__init__(server_address, PP2ProxyHandler)


class PP2ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        if os.environ.get("PP2_PROXY_QUIET", "") == "1":
            return
        super().log_message(fmt, *args)

    def _try_client_write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except OSError:
            self.close_connection = True
            return False

    def _send_json(self, status: int, payload: dict) -> None:
        data = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            self.close_connection = True

    def _forward_single(self, method: str, target: StageTarget) -> None:
        srv: PP2ProxyServer = self.server  # type: ignore[assignment]
        body = _read_request_body(self)
        headers = _filter_request_headers(self.headers)
        if body:
            headers["Content-Length"] = str(len(body))
        headers["Connection"] = "close"

        conn: HTTPConnection | None = None
        headers_sent = False
        try:
            conn = target.connect(timeout=srv.stage_timeout)
            conn.request(method, target.full_path(self.path), body=body if body else None, headers=headers)
            resp = conn.getresponse()
            payload = resp.read()
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            if method != "HEAD":
                self._try_client_write(payload)
        except Exception as exc:  # noqa: BLE001
            if not headers_sent:
                self._send_json(502, {"error": {"message": f"upstream stage error: {exc}", "type": "proxy_error"}})
            else:
                self.close_connection = True
        finally:
            if conn is not None:
                conn.close()

    def _forward_dual_stage(self, method: str) -> None:
        srv: PP2ProxyServer = self.server  # type: ignore[assignment]
        body = _read_request_body(self)
        headers = _filter_request_headers(self.headers)
        headers["Content-Length"] = str(len(body))
        headers["Connection"] = "close"

        # Establish TCP connections to Stage 1 and Stage 0 before sending the
        # request to either stage so an unreachable Stage 1 immediately returns
        # HTTP 502 without admitting the request into Stage 0's 60s PipeTokens wait.
        conn1: HTTPConnection | None = None
        conn0: HTTPConnection | None = None
        try:
            conn1 = srv.stage1.connect(timeout=srv.stage_timeout)
            conn1.connect()
            conn0 = srv.stage0.connect(timeout=srv.stage_timeout)
            conn0.connect()
        except Exception as exc:  # noqa: BLE001
            if conn0 is not None:
                conn0.close()
            if conn1 is not None:
                conn1.close()
            self._send_json(
                502,
                {"error": {"message": f"upstream stage connect error: {exc}", "type": "proxy_error"}},
            )
            return

        s0_result: dict = {}
        t0 = threading.Thread(
            target=_drain_stage0,
            args=(conn0, srv.stage0, method, self.path, dict(headers), body, s0_result),
            daemon=True,
        )
        t0.start()

        headers_sent = False
        client_open = True
        try:
            conn1.request(method, srv.stage1.full_path(self.path), body=body, headers=headers)
            resp1 = conn1.getresponse()
            ctype = (resp1.getheader("Content-Type") or "").lower()
            is_sse = "text/event-stream" in ctype

            if is_sse:
                try:
                    self.send_response(resp1.status, resp1.reason)
                    for k, v in resp1.getheaders():
                        kl = k.lower()
                        if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                            continue
                        self.send_header(k, v)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                except OSError:
                    self.close_connection = True
                    client_open = False
                    headers_sent = True

                # Always drain Stage 1 to EOF even if the downstream client hangs up mid-stream.
                # Abruptly closing Stage 1's HTTP socket cancels Stage 1 alone while Stage 0 waits
                # 60s for PipeTokens records that never arrive, halting the pipeline.
                while True:
                    line = resp1.readline()
                    if not line:
                        break
                    if client_open and not self._try_client_write(line):
                        client_open = False
            else:
                payload = resp1.read()
                # Wait for Stage 0 to finish before returning a non-streaming response with
                # Content-Length so both stages have released their sequence slots before the
                # client issues its next request.
                t0.join(timeout=srv.stage_timeout)
                try:
                    self.send_response(resp1.status, resp1.reason)
                    for k, v in resp1.getheaders():
                        kl = k.lower()
                        if kl in HOP_BY_HOP_HEADERS or kl == "content-length":
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                except OSError:
                    self.close_connection = True
                    client_open = False
                    headers_sent = True
                if client_open:
                    self._try_client_write(payload)
        except Exception as exc:  # noqa: BLE001
            if not headers_sent and client_open:
                self._send_json(502, {"error": {"message": f"stage1 error: {exc}", "type": "proxy_error"}})
            else:
                self.close_connection = True
        finally:
            if conn1 is not None:
                conn1.close()
            t0.join(timeout=srv.stage_timeout)

    def do_GET(self) -> None:  # noqa: N802
        srv: PP2ProxyServer = self.server  # type: ignore[assignment]
        if self.path.split("?", 1)[0] == "/health":
            ok0, st0 = _probe_stage_health(srv.stage0)
            ok1, st1 = _probe_stage_health(srv.stage1)
            both = ok0 and ok1
            self._send_json(
                200 if both else 503,
                {"status": "ok" if both else "unhealthy", "stage0": st0, "stage1": st1},
            )
            return
        self._forward_single("GET", srv.stage1)

    def do_HEAD(self) -> None:  # noqa: N802
        srv: PP2ProxyServer = self.server  # type: ignore[assignment]
        self._forward_single("HEAD", srv.stage1)

    def do_OPTIONS(self) -> None:  # noqa: N802
        srv: PP2ProxyServer = self.server  # type: ignore[assignment]
        self._forward_single("OPTIONS", srv.stage1)

    def do_POST(self) -> None:  # noqa: N802
        self._forward_dual_stage("POST")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Dual-stage OpenAI-compatible HTTP proxy for experimental PP2xTP2 serving."
    )
    ap.add_argument("--host", default=os.environ.get("PP2_PROXY_HOST", "0.0.0.0"), help="Listen address (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PP2_PROXY_PORT", "8000")), help="Listen port (default: 8000)")
    ap.add_argument("--stage0", default=os.environ.get("PP2_STAGE0_URL", "http://127.0.0.1:8080"), help="Stage 0 base URL")
    ap.add_argument("--stage1", default=os.environ.get("PP2_STAGE1_URL", "http://127.0.0.1:8081"), help="Stage 1 base URL")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("PP2_PROXY_TIMEOUT", "600")), help="Upstream request timeout in seconds")
    ap.add_argument("--backlog", type=int, default=int(os.environ.get("PP2_PROXY_BACKLOG", "128")), help="TCP listen backlog (min 128)")
    ap.add_argument("--dry-run", action="store_true", help="Validate arguments, print configuration, and exit 0")
    args = ap.parse_args(argv)

    try:
        s0 = StageTarget(args.stage0)
        s1 = StageTarget(args.stage1)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.port < 1 or args.port > 65535:
        print(f"ERROR: invalid --port {args.port}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(
            f"[dry-run] listen={args.host}:{args.port} stage0={s0.url} stage1={s1.url} "
            f"timeout={args.timeout}s backlog={max(128, args.backlog)}"
        )
        return 0

    server = PP2ProxyServer((args.host, args.port), s0, s1, timeout=args.timeout, backlog=args.backlog)
    print(
        f"pp2_proxy listening on http://{args.host}:{args.port} "
        f"(stage0={s0.url}, stage1={s1.url}, backlog={server.request_queue_size})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
