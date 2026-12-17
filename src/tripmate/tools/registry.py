"""Tool definitions and safe execution. Knows nothing about the LLM provider."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from tripmate.errors import ToolError

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class ToolArgs(BaseModel):
    """Base for tool arguments. Unknown arguments are rejected."""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[ToolArgs]
    func: Callable[..., Any]

    def schema(self) -> dict[str, Any]:
        """Schema in OpenAI function-calling format.

        A `reason` argument is added to every tool. It makes the model state why
        it is calling, which goes into the trace and never reaches the function.
        """
        parameters = self.args_model.model_json_schema()
        parameters.pop("title", None)
        parameters.pop("description", None)
        for prop in parameters["properties"].values():
            prop.pop("title", None)
        parameters["properties"] = {
            "reason": {
                "type": "string",
                "description": "One short sentence: why this call is needed for the user's request.",
            },
            **parameters["properties"],
        }
        parameters["required"] = ["reason", *parameters.get("required", [])]
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            },
        }


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool call as it appears in the trace."""

    tool: str
    arguments: dict[str, Any]
    reason: str
    ok: bool
    output: Any  # the tool's result, or {"code", "message"} on failure

    def for_model(self) -> str:
        key = "result" if self.ok else "error"
        return json.dumps({"ok": self.ok, key: self.output}, ensure_ascii=False)


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(self, name: str, raw_arguments: str) -> ToolCallRecord:
        """Validate and run a call. Failures are returned as records, never raised."""
        arguments: dict[str, Any] = {}
        reason = ""
        try:
            tool = self._tools.get(name)
            if tool is None:
                raise ToolError("unknown_tool", f"There is no tool called '{name}'.")
            arguments = _parse_object(raw_arguments)
            reason = str(arguments.pop("reason", ""))
            arguments = tool.args_model(**arguments).model_dump()
            return ToolCallRecord(name, arguments, reason, True, tool.func(**arguments))
        except ValidationError as error:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors()
            )
            failure = ToolError("invalid_arguments", problems)
        except ToolError as error:
            failure = error
        except Exception as error:  # a tool bug must not crash the conversation
            failure = ToolError("internal_error", f"The tool failed ({type(error).__name__}).")
        output = {"code": failure.code, "message": failure.message}
        return ToolCallRecord(name, arguments, reason, False, output)


def _parse_object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        value = None
    if not isinstance(value, dict):
        raise ToolError("invalid_arguments", "Arguments must be a JSON object.")
    return value
