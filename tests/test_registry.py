import json

import pytest

from tripmate.tools.registry import ShortText, Tool, ToolArgs, ToolRegistry


class EchoArgs(ToolArgs):
    text: ShortText


def echo(text):
    if text == "crash":
        raise RuntimeError("secret detail")
    return text


@pytest.fixture
def tools():
    return ToolRegistry([Tool("echo", "Echo text.", EchoArgs, echo)])


def test_reason_is_recorded_but_not_passed_to_the_function(tools):
    record = tools.execute("echo", '{"reason": "because", "text": "hi"}')
    assert (record.ok, record.output, record.reason) == (True, "hi", "because")
    assert record.arguments == {"text": "hi"}


def test_schema_requires_a_reason(tools):
    assert tools.schemas()[0]["function"]["parameters"]["required"] == ["reason", "text"]


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("echo", "{not json", "invalid_arguments"),
        ("echo", "[]", "invalid_arguments"),
        ("echo", "{}", "invalid_arguments"),
        ("echo", '{"text": "  "}', "invalid_arguments"),
        ("echo", '{"text": "hi", "extra": 1}', "invalid_arguments"),
        ("book_flight", "{}", "unknown_tool"),
        ("echo", '{"text": "crash"}', "internal_error"),
    ],
)
def test_failures_become_error_records(tools, name, arguments, code):
    record = tools.execute(name, arguments)
    assert not record.ok
    assert record.output["code"] == code
    assert "secret detail" not in record.for_model()
    assert json.loads(record.for_model())["ok"] is False
