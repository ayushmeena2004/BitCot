"""Command line interface."""

import argparse
import sys

from tripmate.agent import TripMateAgent
from tripmate.app import build_agent
from tripmate.config import Settings
from tripmate.errors import TripMateError
from tripmate.tracing import configure_logging

HISTORY_MESSAGES = 10


def main() -> int:
    parser = argparse.ArgumentParser(prog="tripmate", description="Ask TripMate about a trip.")
    parser.add_argument("query", nargs="?", help="question to answer; omit it to start a chat")
    parser.add_argument("--quiet", action="store_true", help="hide the reasoning trace")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may default to cp1252

    try:
        settings = Settings.from_env()
        configure_logging(settings.log_file, show_trace=not args.quiet)
        agent = build_agent(settings)
    except TripMateError as error:
        print(f"Setup problem: {error}", file=sys.stderr)
        return 2

    if args.query is None:
        _chat(agent)
        return 0
    result = agent.run(args.query)
    print(f"\nTripMate: {result.answer}")
    return 0 if result.status == "ok" else 1


def _chat(agent: TripMateAgent) -> None:
    print("Ask about a destination. Type 'exit' to leave.")
    history: list[dict[str, str]] = []
    while True:
        try:
            query = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if query.strip().lower() in {"exit", "quit"}:
            return
        result = agent.run(query, history[-HISTORY_MESSAGES:])
        print(f"\nTripMate: {result.answer}")
        if result.status == "ok":
            history += [
                {"role": "user", "content": query},
                {"role": "assistant", "content": result.answer},
            ]


if __name__ == "__main__":
    sys.exit(main())
