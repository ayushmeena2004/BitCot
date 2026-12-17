"""Minimal local web page for TripMate. Standard library only, no extra dependencies.

Serves one HTML page and one JSON endpoint (POST /api/chat). The browser keeps the
chat history and sends it with each question, so the server holds no state.
"""

import argparse
import json
import logging
import sys
import threading
from collections.abc import Sequence
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from tripmate.agent import AgentResult
from tripmate.llm import Message

logger = logging.getLogger(__name__)

PAGE_FILE = Path(__file__).with_name("web_ui.html")
MAX_BODY_BYTES = 32_000
HISTORY_MESSAGES = 10  # same as the command line chat

_PAGE_SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; "
        "script-src 'unsafe-inline'; connect-src 'self'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "no-store",
}


class Runner(Protocol):
    def run(self, query: str, history: Sequence[Message] = ()) -> AgentResult: ...


class RequestError(Exception):
    """A request the server rejects, with the HTTP status to answer with."""

    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def parse_chat_request(payload: Any) -> tuple[str, list[Message]]:
    """Validate the JSON body: {"query": str, "history": [{"role", "content"}, ...]}."""
    if not isinstance(payload, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "The request body must be a JSON object.")
    query = payload.get("query")
    if not isinstance(query, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "'query' must be a string.")
    raw_history = payload.get("history", [])
    if not isinstance(raw_history, list):
        raise RequestError(HTTPStatus.BAD_REQUEST, "'history' must be a list.")
    history: list[Message] = [
        {"role": item["role"], "content": item["content"]}
        for item in raw_history
        if isinstance(item, dict)
        and item.get("role") in {"user", "assistant"}  # never let the page inject "system"
        and isinstance(item.get("content"), str)
    ]
    return query, history[-HISTORY_MESSAGES:]


def result_to_json(result: AgentResult) -> dict[str, Any]:
    return {
        "answer": result.answer,
        "status": result.status,
        "tool_calls": [asdict(call) for call in result.tool_calls],
    }


def make_server(agent: Runner, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    page = PAGE_FILE.read_bytes()
    agent_lock = threading.Lock()  # one question at a time keeps the trace readable

    class Handler(BaseHTTPRequestHandler):
        server_version = "TripMateWeb"

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8", _PAGE_SECURITY_HEADERS)
            elif path == "/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

        def do_POST(self) -> None:
            if self.path.split("?", 1)[0] != "/api/chat":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
                return
            try:
                query, history = parse_chat_request(self._read_json())
            except RequestError as error:
                self._send_json(error.status, {"error": error.message})
                return
            try:
                with agent_lock:
                    result = agent.run(query, history)
            except Exception:  # the agent reports expected failures itself
                logger.exception("web_error")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "Something went wrong. Please try again."},
                )
                return
            self._send_json(HTTPStatus.OK, result_to_json(result))

        def _read_json(self) -> Any:
            # Requiring JSON makes browsers send a CORS preflight for other websites,
            # so a random page cannot make your browser spend your LLM quota.
            if self.headers.get_content_type() != "application/json":
                raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send application/json.")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.") from None
            if length > MAX_BODY_BYTES:
                raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request too large.")
            try:
                return json.loads(self.rfile.read(length) or b"null")
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RequestError(HTTPStatus.BAD_REQUEST, "The body is not valid JSON.") from None

        def _send_json(self, status: HTTPStatus, data: dict[str, Any]) -> None:
            body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})

        def _send(
            self, status: HTTPStatus, body: bytes, content_type: str, headers: dict[str, str]
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # the agent trace is the log; no per-request noise

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(prog="tripmate-web", description="Run TripMate in your browser.")
    parser.add_argument("--host", default="127.0.0.1", help="default: this computer only")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--quiet", action="store_true", help="hide the reasoning trace")
    args = parser.parse_args()

    # Imported here so the module (and its tests) load without the vector store.
    from tripmate.app import build_agent
    from tripmate.config import Settings
    from tripmate.errors import TripMateError
    from tripmate.tracing import configure_logging

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may default to cp1252

    try:
        settings = Settings.from_env()
        configure_logging(settings.log_file, show_trace=not args.quiet)
        agent = build_agent(settings)
        server = make_server(agent, args.host, args.port)
    except TripMateError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Could not start on port {args.port}: {error}. Try --port 8001.", file=sys.stderr)
        return 2

    print(f"TripMate is running at http://{args.host}:{args.port}  (press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
