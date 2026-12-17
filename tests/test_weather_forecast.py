from datetime import date

import httpx
import pytest

from conftest import TODAY, open_meteo_handler, weather_client
from tripmate.errors import ToolError
from tripmate.tools.weather_forecast import build_weather_tool
from tripmate.weather.dates import Period, parse_period
from tripmate.weather.open_meteo import summarise


def get_weather(city, date_or_month, handler=open_meteo_handler):
    return build_weather_tool(weather_client(handler)).func(city, date_or_month)


def test_near_date_uses_live_forecast():
    assert get_weather("Tokyo", "2026-12-20") == {
        "city": "Tokyo",
        "country": "Japan",
        "period": "2026-12-20",
        "basis": "live forecast",
        "conditions": "cold, mostly dry",
        "temp_range_c": [3, 9],
        "precipitation_mm_per_day": 0.0,
    }


@pytest.mark.parametrize("when", ["July", "2027-07-10"])
def test_month_or_far_date_uses_recent_years(when):
    result = get_weather("Tokyo", when)
    assert result["period"] == "typical July"
    assert "not a forecast" in result["basis"]


def test_region_hint_picks_the_right_city():
    assert get_weather("Paris", "May")["country"] == "France"
    assert get_weather("Paris, Texas", "May")["country"] == "United States"


def test_unknown_city():
    with pytest.raises(ToolError) as error:
        get_weather("Atlantis", "May")
    assert error.value.code == "unknown_city"


def test_missing_data():
    def no_days(request):
        if "geocoding" in request.url.host:
            return open_meteo_handler(request)
        return httpx.Response(200, json={"daily": {
            "time": ["2026-12-20"], "temperature_2m_max": [None], "temperature_2m_min": [None],
            "precipitation_sum": [None], "snowfall_sum": [None],
        }})

    with pytest.raises(ToolError) as error:
        get_weather("Tokyo", "2026-12-20", no_days)
    assert error.value.code == "no_weather_data"


def test_timeout_and_server_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    for handler, code in [
        (slow, "weather_timeout"),
        (lambda request: httpx.Response(503), "weather_unavailable"),
        (lambda request: httpx.Response(200, text="not json"), "weather_unavailable"),
    ]:
        with pytest.raises(ToolError) as error:
            get_weather("Tokyo", "May", handler)
        assert error.value.code == code


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("today", Period(12, TODAY)),
        ("Tomorrow", Period(12, date(2026, 12, 15))),
        ("2027-03-05", Period(3, date(2027, 3, 5))),
        ("2027-03", Period(3)),
        ("march", Period(3)),
        ("Sept", Period(9)),
        ("March 2027", Period(3)),
    ],
)
def test_parse_period(text, expected):
    assert parse_period(text, TODAY) == expected


@pytest.mark.parametrize("text", ["someday", "2026-13", "2026-02-30", "32"])
def test_parse_period_rejects_bad_dates(text):
    with pytest.raises(ToolError, match="Could not understand"):
        parse_period(text, TODAY)


def test_summary_describes_snow_and_rain():
    snow = {"low": -5.0, "high": 1.0, "rain": 5.0, "snow": 4.0}
    rain = {"low": -1.0, "high": 3.0, "rain": 5.0, "snow": 0.0}
    dry = {"low": -2.0, "high": 2.0, "rain": 0.0, "snow": 0.0}
    assert summarise([snow])["conditions"] == "freezing, snow"
    assert summarise([snow, rain, dry, dry, dry])["conditions"] == (
        "freezing, occasional snow, occasional rain"
    )
