"""Exception types for the cache-sim tool.

All expected failures derive from :class:`CacheSimError` so the CLI can report
them as clean ``error: ...`` messages with a stable exit code rather than a
traceback.
"""

from __future__ import annotations


class CacheSimError(Exception):
    """Base class for expected cache-sim errors."""

    exit_code: int = 1

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        if exit_code is not None:
            self.exit_code = exit_code


class TraceFormatError(CacheSimError):
    """Raised when a trace file cannot be parsed in the requested format."""

    def __init__(self, path: str, detail: str, line: int | None = None) -> None:
        where = f"{path}:{line}" if line is not None else path
        super().__init__(f"cannot parse trace {where}: {detail}", exit_code=2)


class UnknownTraceFormatError(CacheSimError):
    """Raised when a trace format name is not recognised."""

    def __init__(self, format_name: str, choices) -> None:
        super().__init__(
            f"unknown trace format {format_name!r}; choices: {', '.join(choices)}",
            exit_code=2,
        )


class UnknownPolicyError(CacheSimError):
    """Raised when an eviction policy name is not registered."""

    def __init__(self, policy_name: str, choices) -> None:
        super().__init__(
            f"unknown policy {policy_name!r}; choices: {', '.join(choices)}",
            exit_code=2,
        )


class EmptyTraceError(CacheSimError):
    """Raised when a trace contains no usable records."""

    def __init__(self, path: str) -> None:
        super().__init__(f"trace {path} contains no usable records", exit_code=2)


class InvalidCapacityError(CacheSimError):
    """Raised when a capacity or capacity-range parameter is invalid."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail, exit_code=2)
