"""LLM provider access. The only module that imports the OpenAI SDK."""

from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

from tripmate.errors import LLMError

Message = dict[str, Any]

# The SDK also retries timeouts, so each retry can add a full timeout to the wait.
MAX_RETRIES = 1


@dataclass(frozen=True)
class ToolRequest:
    id: str
    name: str
    arguments: str  # raw JSON, validated by the tool registry


@dataclass(frozen=True)
class LLMReply:
    content: str = ""
    tool_requests: list[ToolRequest] = field(default_factory=list)


class LLMClient(Protocol):
    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply: ...


class OpenAIChatClient:
    """Works with OpenAI and any service offering the same chat completions API."""

    def __init__(self, api_key: str, model: str, base_url: str | None, timeout_s: float) -> None:
        self._client = openai.OpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=MAX_RETRIES
        )
        self._model = model

    def complete(self, messages: list[Message], tools: list[dict[str, Any]]) -> LLMReply:
        options = {"tools": tools} if tools else {}
        try:
            response = self._client.chat.completions.create(
                model=self._model, messages=messages, **options
            )
        except openai.AuthenticationError as error:
            raise LLMError("The LLM provider rejected the API key. Check OPENAI_API_KEY.") from error
        except openai.RateLimitError as error:
            raise LLMError("The LLM rate limit or quota has been reached. Try again later.") from error
        except openai.APITimeoutError as error:
            raise LLMError("The LLM provider took too long to reply.") from error
        except openai.APIConnectionError as error:
            raise LLMError("Could not connect to the LLM provider.") from error
        except openai.APIError as error:
            raise LLMError(f"The LLM request failed: {error.message}") from error

        if not response.choices:
            raise LLMError("The LLM provider returned an empty response.")
        message = response.choices[0].message
        return LLMReply(
            content=(message.content or "").strip(),
            tool_requests=[
                ToolRequest(call.id, call.function.name, call.function.arguments)
                for call in message.tool_calls or []
                if call.type == "function"
            ],
        )
