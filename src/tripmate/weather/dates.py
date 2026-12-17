"""Parse the date or month the model passes to the weather tool."""

import re
from calendar import month_abbr, month_name
from dataclasses import dataclass
from datetime import date, timedelta

from tripmate.errors import ToolError

_MONTHS = {
    name.lower(): number
    for names in (month_name, month_abbr)
    for number, name in enumerate(names)
    if name
} | {"sept": 9}


@dataclass(frozen=True)
class Period:
    """A month, or a single day when `day` is set."""

    month: int
    day: date | None = None


def parse_period(text: str, today: date) -> Period:
    value = text.strip().lower()

    if value in {"today", "now"}:
        return Period(today.month, today)
    if value == "tomorrow":
        day = today + timedelta(days=1)
        return Period(day.month, day)

    try:
        day = date.fromisoformat(value)
        return Period(day.month, day)
    except ValueError:
        pass

    if match := re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        return Period(int(match[1]))
    if match := re.fullmatch(r"([a-z]+)\.?(?:,?\s+\d{4})?", value):
        if month := _MONTHS.get(match[1]):
            return Period(month)

    raise ToolError(
        "invalid_date",
        f"Could not understand '{text}'. Use YYYY-MM-DD, YYYY-MM, a month name "
        "such as 'December', 'today' or 'tomorrow'.",
    )
