"""Shared fixtures. Everything here runs without an API key.

The store uses the real local embedding model; the weather API and LLM are faked.
"""

import json
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from tripmate.knowledge.chunking import load_chunks
from tripmate.knowledge.store import DestinationStore
from tripmate.llm import LLMReply, ToolRequest
from tripmate.tools.destination_guide import build_guide_tool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather_forecast import build_weather_tool
from tripmate.weather.open_meteo import OpenMeteoClient

TODAY = date(2026, 12, 14)
DATA_DIR = Path(__file__).parent.parent / "data" / "destinations"

Handler = Callable[[httpx.Request], httpx.Response]


class ScriptedLLM:
    """Plays back fixed replies and records what it was sent."""

    def __init__(self, *replies: LLMReply | Exception) -> None:
        self._replies = list(replies)
        self.requests: list[dict] = []

    def complete(self, messages, tools) -> LLMReply:
        self.requests.append({"messages": list(messages), "tools": tools})
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name: str, **arguments) -> ToolRequest:
    return ToolRequest(f"call-{name}", name, json.dumps({"reason": "test", **arguments}))


def open_meteo_handler(request: httpx.Request) -> httpx.Response:
    """Fake Open-Meteo: knows Tokyo, Dubai and two places called Paris; always 3 to 9 C."""
    params = request.url.params
    if "geocoding" in request.url.host:
        places = {
            "tokyo": [{"name": "Tokyo", "country": "Japan", "latitude": 35.7, "longitude": 139.7}],
            "dubai": [{"name": "Dubai", "country": "United Arab Emirates",
                       "latitude": 25.1, "longitude": 55.2}],
                        "bangkok": [{"name": "Bangkok", "country": "Thailand",
                         "latitude": 13.8, "longitude": 100.5}],
            "barcelona": [{"name": "Barcelona", "country": "Spain",
                           "latitude": 41.4, "longitude": 2.2}],
            "reykjavik": [{"name": "Reykjavik", "country": "Iceland",
                           "latitude": 64.1, "longitude": -21.9}],
            "paris": [
                {"name": "Paris", "country": "France", "latitude": 48.9, "longitude": 2.3},
                {"name": "Paris", "country": "United States", "admin1": "Texas",
                 "latitude": 33.7, "longitude": -95.6},
            ],
        }
        found = places.get(params["name"].lower())
        return httpx.Response(200, json={"results": found} if found else {})

    start, end = (date.fromisoformat(params[key]) for key in ("start_date", "end_date"))
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    return httpx.Response(200, json={"daily": {
        "time": [day.isoformat() for day in days],
        "temperature_2m_max": [9.0] * len(days),
        "temperature_2m_min": [3.0] * len(days),
        "precipitation_sum": [0.0] * len(days),
        "snowfall_sum": [0.0] * len(days),
    }})


def weather_client(handler: Handler = open_meteo_handler) -> OpenMeteoClient:
    return OpenMeteoClient(transport=httpx.MockTransport(handler), today=lambda: TODAY)


@pytest.fixture(scope="session")
def store() -> DestinationStore:
    return DestinationStore(load_chunks(DATA_DIR))


@pytest.fixture
def registry(store) -> ToolRegistry:
    return ToolRegistry([build_guide_tool(store), build_weather_tool(weather_client())])
