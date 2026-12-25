import pytest

from app.cache_rules import (
    MAX_HEADER_LENGTH,
    CacheControlError,
    CacheRules,
    parse_cache_control,
)


@pytest.mark.parametrize("value", [None, "", "   ", " , ,"])
def test_no_rules_by_default(value):
    assert parse_cache_control(value) == CacheRules()


@pytest.mark.parametrize(
    "value, expected",
    [
        ("no-store", CacheRules(no_store=True)),
        ("no-cache", CacheRules(no_cache=True)),
        ("opt-in", CacheRules(opt_in=True)),
        ("max-age=30", CacheRules(max_age=30)),
        ("max-age=0", CacheRules(max_age=0)),
        ("ttl=120", CacheRules(ttl=120)),
        ("opt-in, ttl=600, max-age=60", CacheRules(opt_in=True, ttl=600, max_age=60)),
        ("  OPT-IN ,  TTL = 600 ", CacheRules(opt_in=True, ttl=600)),  # case and spaces
        ("opt-in,,ttl=5,", CacheRules(opt_in=True, ttl=5)),  # empty parts
        ("future-thing, opt-in, other=1", CacheRules(opt_in=True)),  # unknown directives
        ("ttl=10, ttl=20", CacheRules(ttl=20)),  # the last one wins
        ("max-age=007", CacheRules(max_age=7)),
        ("no-store, no-cache, max-age=5", CacheRules(no_store=True, no_cache=True, max_age=5)),
    ],
)
def test_valid_headers(value, expected):
    assert parse_cache_control(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "ttl",
        "ttl=",
        "ttl=abc",
        "ttl=-5",
        "ttl=1.5",
        "ttl=0",
        'ttl="60"',
        "max-age",
        "max-age=",
        "max-age=-1",
        "max-age=1e3",
        "max-age= 1 2",
        "ttl=1234567890",  # more than 9 digits
        "ttl=\u0663",  # an Arabic-Indic digit, not an ASCII one
        "no-store=1",
        "no-cache=yes",
        "opt-in=true",
        "opt-in, ttl=abc",  # one bad directive spoils the header
        "x" * (MAX_HEADER_LENGTH + 1),
    ],
)
def test_malformed_headers_are_rejected(value):
    with pytest.raises(CacheControlError):
        parse_cache_control(value)


def test_error_messages_never_repeat_the_input():
    for value in ("ttl=abc-secret", "max-age=zzz-secret", "x" * 300):
        with pytest.raises(CacheControlError) as exc:
            parse_cache_control(value)
        assert "secret" not in str(exc.value) and "xxx" not in str(exc.value)


def test_rules_are_immutable():
    rules = CacheRules(ttl=5)
    with pytest.raises(Exception):
        rules.ttl = 6