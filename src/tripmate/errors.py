"""Exceptions with messages that are safe to show to the model or the user."""


class TripMateError(Exception):
    """Base class for expected failures."""


class ConfigError(TripMateError):
    """Settings are missing or invalid."""


class LLMError(TripMateError):
    """The LLM provider could not produce a reply."""


class ToolError(TripMateError):
    """A tool could not do its job.

    `code` is a stable label for logs and tests. The message is sent to the
    model so it can correct its arguments or explain the problem to the user.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
