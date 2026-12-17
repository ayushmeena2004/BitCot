"""Agent loop tests with a scripted LLM.

These check what the loop does with the model's choices. Whether a real model
makes the right choices is tested in test_tool_selection_live.py.
"""

import json
import logging

import httpx
import pytest

from conftest import TODAY, ScriptedLLM, call, weather_client
from tripmate.agent import MAX_QUERY_CHARS, TripMateAgent
from tripmate.errors import LLMError
from tripmate.llm import LLMReply
from tripmate.tools.destination_guide import build_guide_tool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather_forecast import build_weather_tool

GUIDE = call("search_destination_guide", query="packing tips for Tokyo in winter")
WEATHER = call("get_weather_forecast", city="Tokyo", date_or_month="December")


def make_agent(llm, registry, **options):
    return TripMateAgent(llm, registry, today=lambda: TODAY, **options)


def tool_messages(llm):
    """Tool results the model saw in its last request."""
    messages = llm.requests[-1]["messages"]
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool"]


def test_full_multi_tool_flow(registry, caplog):
    """Integration: real RAG search and weather code, answered in one reply."""
    logging.getLogger("tripmate").propagate = True
    caplog.set_level(logging.INFO, logger="tripmate")
    llm = ScriptedLLM(
        LLMReply(tool_requests=[GUIDE, WEATHER]), LLMReply("Pack a warm coat; expect 3 to 9 C.")
    )

    result = make_agent(llm, registry).run("What should I pack for Tokyo in December?")

    assert result.status == "ok"
    assert result.answer == "Pack a warm coat; expect 3 to 9 C."
    assert [c.tool for c in result.tool_calls] == [
        "search_destination_guide",
        "get_weather_forecast",
    ]
    guide, weather = tool_messages(llm)
    assert guide["result"][0].startswith("[Tokyo | Packing Tips]")
    assert weather["result"]["temp_range_c"] == [3, 9]
    assert [r.getMessage() for r in caplog.records] == [
        "query", "decision", "tool_call", "tool_result", "tool_call", "tool_result",
        "decision", "answer",
    ]


def test_tools_can_be_called_in_sequence(registry):
    llm = ScriptedLLM(
        LLMReply(tool_requests=[GUIDE]), LLMReply(tool_requests=[WEATHER]), LLMReply("Done.")
    )
    result = make_agent(llm, registry).run("What should I pack for Tokyo in December?")
    assert len(result.tool_calls) == 2
    assert len(tool_messages(llm)) == 2


def test_no_tool_answer(registry):
    llm = ScriptedLLM(LLMReply("I can't book flights."))
    result = make_agent(llm, registry).run("Book my flight")
    assert (result.answer, result.tool_calls) == ("I can't book flights.", [])


def test_one_failed_tool_does_not_lose_the_other(store):
    registry = ToolRegistry([
        build_guide_tool(store),
        build_weather_tool(weather_client(lambda request: httpx.Response(503))),
    ])
    llm = ScriptedLLM(LLMReply(tool_requests=[GUIDE, WEATHER]), LLMReply("Weather is missing."))
    result = make_agent(llm, registry).run("What should I pack for Tokyo in December?")
    guide, weather = tool_messages(llm)
    assert result.status == "ok"
    assert guide["ok"] is True
    assert weather["error"]["code"] == "weather_unavailable"


@pytest.mark.parametrize("query", ["", "   ", "?!...", "a" * (MAX_QUERY_CHARS + 1)])
def test_bad_input_never_reaches_the_llm(registry, query):
    llm = ScriptedLLM()
    assert make_agent(llm, registry).run(query).status == "invalid_input"
    assert llm.requests == []


def test_llm_failure_gives_a_clear_message(registry):
    result = make_agent(ScriptedLLM(LLMError("Rate limit.")), registry).run("Is Dubai safe?")
    assert result.status == "error"
    assert "Rate limit." in result.answer


def test_empty_model_answer_is_an_error(registry):
    assert make_agent(ScriptedLLM(LLMReply()), registry).run("Is Dubai safe?").status == "error"


def test_repeated_call_runs_once_and_step_limit_forces_an_answer(registry):
    llm = ScriptedLLM(
        LLMReply(tool_requests=[GUIDE]), LLMReply(tool_requests=[GUIDE]), LLMReply("Final.")
    )
    result = make_agent(llm, registry, max_steps=2).run("Pack for Tokyo?")
    assert result.answer == "Final."
    assert len(result.tool_calls) == 1
    assert llm.requests[-1]["tools"] == []


def test_history_is_sent_before_the_new_query(registry):
    llm = ScriptedLLM(LLMReply("Hi."))
    make_agent(llm, registry).run("In May", [{"role": "user", "content": "Pack for Paris?"}])
    assert [m["content"] for m in llm.requests[0]["messages"][1:]] == ["Pack for Paris?", "In May"]
