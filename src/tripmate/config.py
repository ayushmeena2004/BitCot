"""Settings, read from environment variables (and .env if present)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from tripmate.errors import ConfigError


@dataclass(frozen=True)
class Settings:
    api_key: str = field(repr=False)  # keep the key out of logs and tracebacks
    base_url: str | None = None
    model: str = "gpt-4o-mini"
    data_dir: Path = Path("data/destinations")
    log_file: Path = Path("logs/tripmate.jsonl")
    llm_timeout_s: float = 60.0
    weather_timeout_s: float = 10.0
    max_steps: int = 5
    top_k: int = 3
    min_similarity: float = 0.25

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(find_dotenv(usecwd=True))
        # The OpenAI SDK reads OPENAI_BASE_URL itself, and an empty value (as in
        # .env.example) would be used as a URL. Remove it so the SDK default applies.
        if not os.getenv("OPENAI_BASE_URL", "").strip():
            os.environ.pop("OPENAI_BASE_URL", None)
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ConfigError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return cls(
            api_key=api_key,
            base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
            model=os.getenv("TRIPMATE_MODEL", "").strip() or cls.model,
            data_dir=Path(os.getenv("TRIPMATE_DATA_DIR") or cls.data_dir),
            log_file=Path(os.getenv("TRIPMATE_LOG_FILE") or cls.log_file),
            llm_timeout_s=_number("TRIPMATE_LLM_TIMEOUT_S", cls.llm_timeout_s),
            weather_timeout_s=_number("TRIPMATE_WEATHER_TIMEOUT_S", cls.weather_timeout_s),
            max_steps=int(_number("TRIPMATE_MAX_STEPS", cls.max_steps)),
            top_k=int(_number("TRIPMATE_TOP_K", cls.top_k)),
            min_similarity=_number("TRIPMATE_MIN_SIMILARITY", cls.min_similarity),
        )


def _number(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ConfigError(f"{name} must be a positive number, got {raw!r}.")
    return value
