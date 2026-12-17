"""Trace output: JSON lines in a file, and a readable version on the console."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "run_id": getattr(record, "run_id", None),
            "event": record.getMessage(),
            **getattr(record, "data", {}),
        }
        return json.dumps(entry, ensure_ascii=False, default=str)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        lines = [f"[trace] {record.getMessage()}"]
        for key, value in getattr(record, "data", {}).items():
            if isinstance(value, list) and value and key == "output":
                lines.append(f"          {key}:")
                lines.extend(f"            - {item}" for item in value)
            else:
                text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                lines.append(f"          {key}: {text}")
        return "\n".join(lines)


def configure_logging(log_file: Path, show_trace: bool) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    to_file = logging.FileHandler(log_file, encoding="utf-8")
    to_file.setFormatter(JsonFormatter())
    handlers: list[logging.Handler] = [to_file]
    if show_trace:
        to_console = logging.StreamHandler(sys.stderr)
        to_console.setFormatter(ConsoleFormatter())
        # The answer is printed by the CLI itself.
        to_console.addFilter(lambda record: record.getMessage() != "answer")
        handlers.append(to_console)

    root = logging.getLogger("tripmate")
    root.handlers = handlers
    root.setLevel(logging.INFO)
    root.propagate = False
