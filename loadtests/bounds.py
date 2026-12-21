"""Token bucket admission bound for unit-cost requests starting with a full bucket."""


def max_admitted(burst: int, limit_per_min: int, *, elapsed_ms: int) -> int:
    """Use exact Redis milliseconds or a conservative upper bound on them."""
    if burst <= 0 or limit_per_min <= 0 or elapsed_ms < 0:
        raise ValueError("Invalid token bucket parameters")
    return burst + limit_per_min * elapsed_ms // 60_000


def completion_bound(burst: int, limit_per_min: int, elapsed_ns: int) -> int:
    """The difference of two floored Redis timestamps is at most ceil(elapsed_ms)."""
    if elapsed_ns < 0:
        raise ValueError("Elapsed time cannot be negative")
    return max_admitted(burst, limit_per_min, elapsed_ms=(elapsed_ns + 999_999) // 1_000_000)
