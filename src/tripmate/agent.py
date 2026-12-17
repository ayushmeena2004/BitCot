"""The agent loop: the model picks tools, the loop runs them, the model answers."""

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from tripmate.errors import LLMError
from tripmate.llm import LLMClient, LLMReply, Message
from tripmate.prompts import system_prompt
from tripmate.tools.registry import ToolCallRecord, ToolRegistry

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000


@dataclass(frozen=True)
class AgentResult:
    answer: str
    status: Literal["ok", "invalid_input", "error"]
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class TripMateAgent:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        max_steps: int = 5,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._llm = llm
        self._registry = registry
        self._max_steps = max_steps
        self._today = today

    def run(self, query: str, history: Sequence[Message] = ()) -> AgentResult:
        """Answer one query. `history` holds earlier user and assistant messages."""
        run_id = uuid.uuid4().hex[:8]
        _log(run_id, "query", query=query)

        if problem := _check_query(query):
            _log(run_id, "invalid_input", logging.WARNING, message=problem)
            return AgentResult(problem, "invalid_input")

        messages: list[Message] = [
            {"role": "system", "content": system_prompt(self._today())},
            *history,
            {"role": "user", "content": query.strip()},
        ]
        calls: dict[tuple[str, str], ToolCallRecord] = {}
        try:
            answer = self._loop(run_id, messages, calls)
        except LLMError as error:
            _log(run_id, "llm_error", logging.ERROR, message=str(error))
            answer = f"Sorry, I can't answer right now. {error}"
            return AgentResult(answer, "error", list(calls.values()))

        _log(run_id, "answer", tools_used=[c.tool for c in calls.values()], answer=answer)
        return AgentResult(answer, "ok", list(calls.values()))

    def _loop(
        self,
        run_id: str,
        messages: list[Message],
        calls: dict[tuple[str, str], ToolCallRecord],
    ) -> str:
        for step in range(1, self._max_steps + 1):
            reply = self._llm.complete(messages, self._registry.schemas())
            _log(
                run_id,
                "decision",
                step=step,
                action="call_tools" if reply.tool_requests else "answer",
                tools=[request.name for request in reply.tool_requests],
            )
            if not reply.tool_requests:
                return _require_answer(reply)

            messages.append(_assistant_message(reply))
            for request in reply.tool_requests:
                record = self._call_tool(run_id, request.name, request.arguments, calls)
                messages.append(
                    {"role": "tool", "tool_call_id": request.id, "content": record.for_model()}
                )

        # Out of steps: offer no tools, so the model has to answer with what it has.
        _log(run_id, "step_limit", logging.WARNING, max_steps=self._max_steps)
        return _require_answer(self._llm.complete(messages, []))

    def _call_tool(
        self,
        run_id: str,
        name: str,
        arguments: str,
        calls: dict[tuple[str, str], ToolCallRecord],
    ) -> ToolCallRecord:
        key = (name, arguments)
        if key in calls:
            _log(run_id, "tool_call_reused", tool=name)
            return calls[key]
        record = calls[key] = self._registry.execute(name, arguments)
        _log(
            run_id,
            "tool_call",
            tool=name,
            arguments=record.arguments,
            reason=record.reason or "(the model gave no reason)",
        )
        _log(
            run_id,
            "tool_result" if record.ok else "tool_error",
            logging.INFO if record.ok else logging.WARNING,
            tool=name,
            output=record.output,
        )
        return record


def _check_query(query: str) -> str | None:
    """Return a message for the user if the query cannot be processed."""
    if not any(char.isalnum() for char in query):
        return "Please type a travel question, for example: What should I pack for Tokyo in December?"
    if len(query) > MAX_QUERY_CHARS:
        return f"That message is too long. Please keep it under {MAX_QUERY_CHARS} characters."
    return None


def _require_answer(reply: LLMReply) -> str:
    if not reply.content:
        raise LLMError("The model returned an empty answer. Please try rephrasing.")
    return reply.content


def _assistant_message(reply: LLMReply) -> Message:
    return {
        "role": "assistant",
        "content": reply.content,
        "tool_calls": [
            {
                "id": request.id,
                "type": "function",
                "function": {"name": request.name, "arguments": request.arguments},
            }
            for request in reply.tool_requests
        ],
    }


def _log(run_id: str, event: str, level: int = logging.INFO, **data: Any) -> None:
    logger.log(level, event, extra={"run_id": run_id, "data": data})
