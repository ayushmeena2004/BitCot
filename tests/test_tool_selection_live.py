"""Does the real model pick the right tools? Run with: pytest -m live

Needs the LLM settings from .env. Weather is faked, so only the model varies.
"""

import pytest

from conftest import TODAY
from tripmate.agent import TripMateAgent
from tripmate.config import Settings
from tripmate.errors import ConfigError
from tripmate.llm import OpenAIChatClient

GUIDE, WEATHER = "search_destination_guide", "get_weather_forecast"

CASES = [
    # single tool
    ("Do I need a visa for Barcelona with an Indian passport?", {GUIDE}),
    ("Is it rude not to tip in Reykjavik restaurants?", {GUIDE}),
    ("How hot is Bangkok in April?", {WEATHER}),
    ("What will the weather be in Tokyo on 20 December 2026?", {WEATHER}),
    # both tools
    ("What should I pack for Tokyo in December?", {GUIDE, WEATHER}),
    ("Help me pack for a trip to Barcelona in July.", {GUIDE, WEATHER}),
    # no tool
    ("Can you book my flight to Bangkok?", set()),
    ("Write a Python function that sorts a list.", set()),
    ("What should I pack?", set()),
    ("What should I pack for Barcelona?", set()),
]


@pytest.fixture(scope="module")
def llm():
    try:
        settings = Settings.from_env()
    except ConfigError as error:
        pytest.skip(str(error))
    return OpenAIChatClient(
        settings.api_key, settings.model, settings.base_url, settings.llm_timeout_s
    )


@pytest.mark.live
@pytest.mark.parametrize(("query", "expected"), CASES, ids=[query for query, _ in CASES])
def test_model_selects_expected_tools(llm, registry, query, expected):
    result = TripMateAgent(llm, registry, today=lambda: TODAY).run(query)
    assert result.status == "ok", result.answer
    assert {call.tool for call in result.tool_calls} == expected, result.answer


@pytest.mark.live
def test_follow_up_uses_the_conversation(llm, registry):
    history = [
        {"role": "user", "content": "What should I pack for Barcelona?"},
        {"role": "assistant", "content": "When are you travelling?"},
    ]
    result = TripMateAgent(llm, registry, today=lambda: TODAY).run("In July", history)
    assert result.status == "ok", result.answer
    assert {call.tool for call in result.tool_calls} == {GUIDE, WEATHER}, result.answer
