"""Wires the settings, tools, LLM and agent together."""

from tripmate.agent import TripMateAgent
from tripmate.config import Settings
from tripmate.knowledge.chunking import load_chunks
from tripmate.knowledge.store import DestinationStore
from tripmate.llm import OpenAIChatClient
from tripmate.tools.destination_guide import build_guide_tool
from tripmate.tools.registry import ToolRegistry
from tripmate.tools.weather_forecast import build_weather_tool
from tripmate.weather.open_meteo import OpenMeteoClient


def build_registry(settings: Settings) -> ToolRegistry:
    store = DestinationStore(
        load_chunks(settings.data_dir), settings.top_k, settings.min_similarity
    )
    return ToolRegistry(
        [
            build_guide_tool(store),
            build_weather_tool(OpenMeteoClient(settings.weather_timeout_s)),
        ]
    )


def build_agent(settings: Settings) -> TripMateAgent:
    llm = OpenAIChatClient(
        settings.api_key, settings.model, settings.base_url, settings.llm_timeout_s
    )
    return TripMateAgent(llm, build_registry(settings), settings.max_steps)
