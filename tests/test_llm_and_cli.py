import json

import httpx
import openai
import pytest

from tripmate import cli
from tripmate.errors import LLMError
from tripmate.llm import OpenAIChatClient, ToolRequest
from tripmate.config import Settings


def client_returning(status: int, body: dict) -> OpenAIChatClient:
    client = OpenAIChatClient("test-key", "test-model", None, 5)
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=body))
    client._client = openai.OpenAI(
        api_key="test-key", http_client=httpx.Client(transport=transport), max_retries=0
    )
    return client


def test_tool_calls_are_parsed():
    function = {"name": "echo", "arguments": json.dumps({"text": "hi"})}
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "1", "type": "function", "function": function}],
    }
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}]}
    reply = client_returning(200, body).complete([], [])
    assert reply.content == ""
    assert reply.tool_requests == [ToolRequest("1", "echo", '{"text": "hi"}')]


@pytest.mark.parametrize(("status", "text"), [(401, "API key"), (429, "quota"), (500, "failed")])
def test_provider_errors_are_explained(status, text):
    with pytest.raises(LLMError, match=text):
        client_returning(status, {"error": {"message": "nope"}}).complete([], [])


def test_missing_key_stops_with_instructions(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr("sys.argv", ["tripmate", "hello"])
    assert cli.main() == 2
    assert ".env.example" in capsys.readouterr().err

def test_empty_base_url_in_env_falls_back_to_openai_default(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setattr("tripmate.config.find_dotenv", lambda **_: "")
    settings = Settings.from_env()
    client = OpenAIChatClient(settings.api_key, settings.model, settings.base_url, 5)
    assert str(client._client.base_url).startswith("https://api.openai.com")