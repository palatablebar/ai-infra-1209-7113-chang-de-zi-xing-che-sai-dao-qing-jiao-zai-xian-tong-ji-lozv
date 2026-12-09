"""Standard-library ThreadingHTTPServer exposing velodrome ranking, policy, journal, and eval APIs."""

from __future__ import annotations

import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from velodrome_track_rank.rank_orchestrator import (
    OrchestratorRequestError,
    VelodromeRankOrchestrator,
)

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and policy hash probe"},
    {"method": "GET", "path": "/routes", "summary": "JSON route manifest"},
    {"method": "POST", "path": "/api/track/rank", "summary": "End-to-end slot scoring, mixing, and maint filter"},
    {"method": "POST", "path": "/api/track/reservations/batch", "summary": "Peak-hour coalesced reservation batch with invariant per-order schedules"},
    {"method": "POST", "path": "/api/track/batch", "summary": "Alias of /api/track/reservations/batch"},
    {"method": "POST", "path": "/api/track/diversify", "summary": "Sliding-window pace diversity mixer"},
    {"method": "POST", "path": "/api/track/maint-filter", "summary": "Half-open plank maintenance filter & decay rerank"},
    {"method": "GET", "path": "/api/policy/state", "summary": "Active policy version, history, and cache state"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Optimistic-locked policy publish"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Optimistic-locked policy rollback"},
    {"method": "POST", "path": "/api/eval/rank", "summary": "Offline NDCG@k, MRR, ILD ranking evaluation"},
    {"method": "GET", "path": "/api/journal/chain", "summary": "SHA-256 hash-chained decision journal verification"},
)


def make_handler_class(orchestrator: VelodromeRankOrchestrator) -> type[BaseHTTPRequestHandler]:
    """Bind a VelodromeRankOrchestrator instance into a BaseHTTPRequestHandler subclass."""

    class VelodromeRequestHandler(BaseHTTPRequestHandler):
        server_version = "VelodromeTrackRank/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self, max_bytes: int = 2 * 1024 * 1024) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                content_length = int(raw_len)
            except ValueError as exc:
                raise OrchestratorRequestError("INVALID_CONTENT_LENGTH", "invalid Content-Length header") from exc
            if content_length <= 0:
                raise OrchestratorRequestError("EMPTY_REQUEST_BODY", "JSON request body is required")
            if content_length > max_bytes:
                raise OrchestratorRequestError("PAYLOAD_TOO_LARGE", f"request body exceeds {max_bytes // (1024 * 1024)}MB limit")
            raw_bytes = self.rfile.read(content_length)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise OrchestratorRequestError("MALFORMED_JSON", f"malformed JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise OrchestratorRequestError("INVALID_JSON_OBJECT", "JSON root value must be an object")
            return parsed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/healthz":
                    active = orchestrator.vault.get_active_policy()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "ok": True,
                            "service": "velodrome_track_rank",
                            "policy_version": active.version,
                            "config_hash": active.config_hash,
                        },
                    )
                    return
                if path == "/routes":
                    self._send_json(HTTPStatus.OK, {"ok": True, "routes": list(ROUTE_MANIFEST)})
                    return
                if path == "/api/policy/state":
                    self._send_json(HTTPStatus.OK, orchestrator.get_policy_state())
                    return
                if path == "/api/journal/chain":
                    self._send_json(HTTPStatus.OK, orchestrator.get_journal_chain())
                    return
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error_code": "ROUTE_NOT_FOUND", "message": f"unknown route: {path}"},
                )
            except OrchestratorRequestError as exc:
                self._send_json(exc.status_code, {"ok": False, "error_code": exc.code, "message": str(exc)})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error_code": "INTERNAL_ERROR", "message": str(exc)},
                )

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/api/track/rank":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.rank_pipeline(body))
                    return
                if path in ("/api/track/reservations/batch", "/api/track/batch"):
                    body = self._read_json_body(max_bytes=16 * 1024 * 1024)
                    self._send_json(HTTPStatus.OK, orchestrator.run_reservation_batch(body))
                    return
                if path == "/api/track/diversify":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.diversify_only(body))
                    return
                if path == "/api/track/maint-filter":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.maint_filter_only(body))
                    return
                if path == "/api/policy/publish":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.publish_policy(body))
                    return
                if path == "/api/policy/rollback":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.rollback_policy(body))
                    return
                if path == "/api/eval/rank":
                    body = self._read_json_body()
                    self._send_json(HTTPStatus.OK, orchestrator.evaluate_cases(body))
                    return
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"ok": False, "error_code": "ROUTE_NOT_FOUND", "message": f"unknown route: {path}"},
                )
            except OrchestratorRequestError as exc:
                self._send_json(exc.status_code, {"ok": False, "error_code": exc.code, "message": str(exc)})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "error_code": "BAD_REQUEST", "message": str(exc)},
                )

    return VelodromeRequestHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    orchestrator: VelodromeRankOrchestrator | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given host, port, and orchestrator."""
    orch = orchestrator or VelodromeRankOrchestrator()
    handler_cls = make_handler_class(orch)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> int:
    host = os.environ.get("VELODROME_HOST", "0.0.0.0")
    port = int(os.environ.get("VELODROME_PORT", "8000"))
    server = create_server(host=host, port=port)
    print(f"velodrome_track_rank listening on http://{host}:{port}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
