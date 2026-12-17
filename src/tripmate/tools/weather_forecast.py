"""Tool: weather for a city on a date or in a month."""

from typing import Any

from pydantic import Field

from tripmate.tools.registry import ShortText, Tool, ToolArgs
from tripmate.weather.open_meteo import OpenMeteoClient


class WeatherArgs(ToolArgs):
    city: ShortText = Field(
        description="City name, optionally with a country, e.g. 'Paris' or 'Paris, France'."
    )
    date_or_month: ShortText = Field(
        description=(
            "'YYYY-MM-DD', a month such as 'December', 'today' or 'tomorrow'. "
            "Convert anything else, such as 'next Friday' or 'in winter', to one of these."
        )
    )


def build_weather_tool(client: OpenMeteoClient) -> Tool:
    def get_weather_forecast(city: str, date_or_month: str) -> dict[str, Any]:
        return client.get_forecast(city, date_or_month)

    return Tool(
        name="get_weather_forecast",
        description=(
            "Get expected weather for any city: conditions, average low and high in Celsius, "
            "and precipitation. Dates within the next 16 days use a live forecast; months and "
            "later dates use recent-year averages, as stated in the 'basis' field."
        ),
        args_model=WeatherArgs,
        func=get_weather_forecast,
    )
