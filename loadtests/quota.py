"""Shared production token-bucket header contract (unit-cost requests)."""


def quota_number(value):
    if not isinstance(value, str):
        return -1
    return int(value) if value.isascii() and value.isdecimal() and len(value) <= 12 else -1


def plausible_quota(remaining, reset, retry, burst, limit):
    """Intersect floored balance and rounded waits as in app/ratelimit.py."""
    if not 0 <= remaining < burst or reset < 1:
        return False
    low = remaining * 60_000
    high = min(low + 59_999, (burst - 1) * 60_000) if retry is None else 59_999
    waits = [(burst, reset)]
    if retry is not None:
        if remaining != 0 or not 1 <= retry <= reset:
            return False
        waits.append((1, retry))

    # Each wait constrains balance minus rollback_ms * limit. Both waits
    # must work for the same fractional balance and lag (0..5000 ms).
    minimum, maximum = low - 5000 * limit, high
    for target, seconds in waits:
        minimum = max(minimum, target * 60_000 - seconds * 1000 * limit)
        maximum = min(maximum, target * 60_000 - (seconds - 1) * 1000 * limit - 1)
    lag = max(0, (low - maximum + limit - 1) // limit)
    return minimum <= maximum and lag <= 5000 and high - lag * limit >= minimum
