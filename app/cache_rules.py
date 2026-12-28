"""The X-Gateway-Cache-Control request header.

A comma-separated list of directives, modelled on HTTP's Cache-Control:

    no-store     do not read from or write to the cache for this request
    no-cache     skip the lookup, but store the fresh answer (refresh the entry)
    max-age=N    accept a cached answer only if it is younger than N seconds
    ttl=N        keep the answer N seconds (at least 1; capped by CACHE_MAX_TTL_SECONDS)
    no-semantic  allow exact caching only
    opt-in       cache this request even though it has no temperature or a high one

Names are case-insensitive. Unknown directives are ignored, so newer clients keep working.
A known directive with a bad value is an error and is never silently ignored: a client that
asked for fresh data must not get stale data because of a typo. If a directive repeats, the
last one wins. Error messages never repeat the client's input.
"""

import re
from dataclasses import dataclass

HEADER = "X-Gateway-Cache-Control"
MAX_HEADER_LENGTH = 256

_SECONDS = re.compile(r"[0-9]{1,9}")  # ASCII digits only (\d would accept other scripts)
_FLAGS = ("no-store", "no-cache", "opt-in", "no-semantic")
_NUMBERS = ("max-age", "ttl")


class CacheControlError(ValueError):
    """The header is malformed."""


@dataclass(frozen=True)
class CacheRules:
    no_store: bool = False
    no_cache: bool = False
    max_age: int | None = None
    ttl: int | None = None
    opt_in: bool = False
    no_semantic: bool = False


def parse_cache_control(value: str | None) -> CacheRules:
    """Parse the header value. Raises CacheControlError if a known directive is malformed."""
    if value is None:
        return CacheRules()
    if len(value) > MAX_HEADER_LENGTH:
        raise CacheControlError(f"{HEADER} is longer than {MAX_HEADER_LENGTH} characters")

    flags = {name: False for name in _FLAGS}
    numbers: dict[str, int | None] = {name: None for name in _NUMBERS}
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        name, separator, raw = part.partition("=")
        name, raw = name.strip().lower(), raw.strip()
        if name in flags:
            if separator:
                raise CacheControlError(f"{name} does not take a value")
            flags[name] = True
        elif name in numbers:
            if not separator or not _SECONDS.fullmatch(raw):
                raise CacheControlError(f"{name} must be a whole number of seconds")
            number = int(raw)
            if name == "ttl" and number < 1:
                raise CacheControlError("ttl must be at least 1 second")
            numbers[name] = number
        # any other directive is ignored

    return CacheRules(
        no_store=flags["no-store"],
        no_cache=flags["no-cache"],
        max_age=numbers["max-age"],
        ttl=numbers["ttl"],
        opt_in=flags["opt-in"],
        no_semantic=flags["no-semantic"],
    )