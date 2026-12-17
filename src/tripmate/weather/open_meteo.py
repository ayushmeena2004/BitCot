"""Weather from Open-Meteo, which is free and needs no API key.

Days inside the forecast window use the live forecast. Months and later dates
use daily records from recent years, because no real forecast exists for them.
"""

from calendar import month_name, monthrange
from collections.abc import Callable
from datetime import date
from statistics import mean
from typing import Any

import httpx

from tripmate.errors import ToolError
from tripmate.weather.dates import Period, parse_period

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

FORECAST_DAYS = 16  # including today
HISTORY_YEARS = 3
WET_DAY_MM = 1.0
SNOW_DAY_CM = 0.5

_DAILY = {
    "high": "temperature_2m_max",
    "low": "temperature_2m_min",
    "rain": "precipitation_sum",
    "snow": "snowfall_sum",
}
# Upper limit of the average temperature for each word.
_TEMPERATURE_WORDS = [
    (0, "freezing"), (10, "cold"), (17, "cool"), (23, "mild"), (28, "warm"), (33, "hot"),
]

Day = dict[str, Any]


class OpenMeteoClient:
    def __init__(
        self,
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self._http = httpx.Client(
            timeout=timeout_s, transport=transport or httpx.HTTPTransport(retries=1)
        )
        self._today = today

    def get_forecast(self, city: str, date_or_month: str) -> dict[str, Any]:
        today = self._today()
        period = parse_period(date_or_month, today)
        place = self._find_place(city)

        if period.day and 0 <= (period.day - today).days < FORECAST_DAYS:
            days = self._fetch_days(FORECAST_URL, place, period.day, period.day)
            label, basis = period.day.isoformat(), "live forecast"
        else:
            days = self._recent_years(place, period, today)
            label = f"typical {month_name[period.month]}"
            basis = f"average of the last {HISTORY_YEARS} years, not a forecast"
        if not days:
            raise ToolError("no_weather_data", f"No weather data for {city} in {date_or_month}.")

        return {
            "city": place["name"],
            "country": place.get("country", "unknown"),
            "period": label,
            "basis": basis,
            **summarise(days),
        }

    def _find_place(self, city: str) -> dict[str, Any]:
        """Look up coordinates. 'Paris, Texas' uses the part after the comma as a hint."""
        name, _, hint = (part.strip() for part in city.partition(","))
        results = self._get(GEOCODING_URL, {"name": name, "count": 10}).get("results")
        if not results:
            raise ToolError("unknown_city", f"No city called '{city}' was found.")
        for place in results:
            regions = {place.get(key, "").lower() for key in ("country", "country_code", "admin1")}
            if hint and hint.lower() in regions:
                return place
        return results[0]

    def _recent_years(self, place: dict[str, Any], period: Period, today: date) -> list[Day]:
        month = period.month
        last_year = today.year if month < today.month else today.year - 1
        start = date(last_year - HISTORY_YEARS + 1, month, 1)
        end = date(last_year, month, monthrange(last_year, month)[1])
        days = self._fetch_days(ARCHIVE_URL, place, start, end)
        return [day for day in days if date.fromisoformat(day["date"]).month == month]

    def _fetch_days(self, url: str, place: dict[str, Any], start: date, end: date) -> list[Day]:
        params = {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": ",".join(_DAILY.values()),
            "timezone": "auto",
        }
        daily = self._get(url, params).get("daily", {})
        days = [
            {"date": day, **{key: daily[field][i] for key, field in _DAILY.items()}}
            for i, day in enumerate(daily.get("time", []))
        ]
        # Recent days can be missing from the archive.
        return [day for day in days if None not in day.values()]

    def _get(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._http.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException as error:
            raise ToolError("weather_timeout", "The weather service took too long to reply.") from error
        except (httpx.HTTPError, ValueError) as error:
            raise ToolError("weather_unavailable", "The weather service is unavailable.") from error


def summarise(days: list[Day]) -> dict[str, Any]:
    """Reduce daily records to the fields the agent needs."""
    low, high = mean(d["low"] for d in days), mean(d["high"] for d in days)
    average = (low + high) / 2
    words = [next((word for limit, word in _TEMPERATURE_WORDS if average < limit), "very hot")]

    snow_share = sum(d["snow"] >= SNOW_DAY_CM for d in days) / len(days)
    rain_share = sum(
        d["rain"] >= WET_DAY_MM and d["snow"] < SNOW_DAY_CM for d in days
    ) / len(days)
    often, sometimes = ("", "") if len(days) == 1 else ("frequent ", "occasional ")
    if snow_share >= 0.05:
        words.append(f"{often if snow_share >= 0.4 else sometimes}snow")
    if rain_share >= 0.15:
        words.append(f"{often if rain_share >= 0.4 else sometimes}rain")
    if len(words) == 1:
        words.append("mostly dry")

    return {
        "conditions": ", ".join(words),
        "temp_range_c": [round(low), round(high)],
        "precipitation_mm_per_day": round(mean(d["rain"] for d in days), 1),
    }
