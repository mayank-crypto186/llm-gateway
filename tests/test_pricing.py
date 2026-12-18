import logging
from decimal import Decimal

import pytest

from app import pricing
from app.config import settings
from app.pricing import (
    PriceConfigError,
    build_prices,
    calculate_cost,
    format_usd,
    load_prices,
    log_unpriced,
    routed_targets,
    unpriced_routed_models,
)
from app.router import build_router, load_router
from app.tokens import TokenUsage

KNOWN = {"groq", "gemini"}

GOOD = {
    "provider": "gemini",
    "input": 1,
    "output": 2,
    "as_of": "2026-12-01",
    "source": "https://example.com/pricing",
}


@pytest.fixture(autouse=True)
def clean_warnings():
    pricing._reset_for_tests()
    yield
    pricing._reset_for_tests()


def make_table(input_price=0.30, output_price=2.50, **extra):
    entry = {**GOOD, "input": input_price, "output": output_price, **extra}
    return build_prices({"models": {"gem-x": entry}}, KNOWN)


def usage(prompt, completion, source="provider"):
    return TokenUsage(prompt, completion, prompt + completion, source)


# ---------- the arithmetic ----------
def test_cost_is_input_plus_output():
    cost = calculate_cost(make_table(0.30, 2.50), "gemini", "gem-x", usage(1000, 500))
    assert cost.priced
    assert cost.input_cost == Decimal("0.0003")  # 1000 tokens at 0.30 per million
    assert cost.output_cost == Decimal("0.00125")  # 500 tokens at 2.50 per million
    assert cost.amount == Decimal("0.00155")


def test_float_prices_do_not_introduce_float_errors():
    # 10 million tokens at 0.1 per million is exactly 1.0 (a float 0.1 would drift)
    cost = calculate_cost(make_table(0.1, 0.1), "gemini", "gem-x", usage(10_000_000, 0))
    assert cost.amount == Decimal("1")


def test_zero_tokens_cost_nothing():
    cost = calculate_cost(make_table(), "gemini", "gem-x", usage(0, 0))
    assert cost.priced and cost.amount == 0


def test_a_free_model_is_priced_at_zero_not_unknown():
    cost = calculate_cost(make_table(0, 0), "gemini", "gem-x", usage(1000, 1000))
    assert cost.priced and cost.amount == 0


def test_rounding_is_half_up_at_ten_decimals():
    # 1 token at 0.123456789 per million = 0.000000123456789 -> 0.0000001235
    cost = calculate_cost(
        make_table(0.123456789, 0), "gemini", "gem-x", usage(1, 0)
    )
    assert cost.input_cost == Decimal("0.0000001235")


def test_large_requests_are_exact():
    cost = calculate_cost(
        make_table(2.5, 10), "gemini", "gem-x", usage(2_000_000, 1_000_000)
    )
    assert cost.amount == Decimal("15")


def test_the_usage_source_is_carried_through():
    cost = calculate_cost(make_table(), "gemini", "gem-x", usage(10, 10, "estimated"))
    assert cost.usage_source == "estimated"


def test_format_usd_is_fixed_point_with_ten_decimals():
    assert format_usd(Decimal("0.000000123")) == "0.0000001230"
    assert format_usd(Decimal("1E-7")) == "0.0000001000"
    assert format_usd(Decimal("12")) == "12.0000000000"
    assert "E" not in format_usd(Decimal("1E-10"))


# ---------- unknown prices: unknown cost, never zero ----------
def test_unknown_model_has_no_cost_and_warns_once(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.usage")
    table = make_table()
    first = calculate_cost(table, "gemini", "other-model", usage(10, 10))
    second = calculate_cost(table, "gemini", "other-model", usage(10, 10))
    assert (first.priced, first.amount) == (False, None)
    assert (second.priced, second.amount) == (False, None)
    warnings = [m for m in caplog.messages if "cost unavailable" in m]
    assert len(warnings) == 1
    assert "gemini" in warnings[0] and "other-model" in warnings[0]


def test_same_model_name_under_another_provider_is_a_different_price():
    assert not calculate_cost(make_table(), "groq", "gem-x", usage(1, 1)).priced


@pytest.mark.parametrize("input_price, output_price", [(None, None), (1, None), (None, 1)])
def test_null_or_partial_prices_are_unknown(input_price, output_price):
    entry = {"provider": "gemini", "input": input_price, "output": output_price}
    if input_price is not None or output_price is not None:
        entry.update(as_of="2026-12-01", source="https://example.com")
    table = build_prices({"models": {"gem-x": entry}}, KNOWN)
    cost = calculate_cost(table, "gemini", "gem-x", usage(10, 10))
    assert (cost.priced, cost.amount) == (False, None)


# ---------- validating the config ----------
BAD_CONFIGS = [
    [],  # not a mapping
    {},  # no models section
    {"models": {}},
    {"models": []},
    {"currency": "EUR", "models": {"m": GOOD}},
    {"models": {"m": "not-a-mapping"}},
    {"models": {"m": {**GOOD, "provider": "openai"}}},
    {"models": {"m": {k: v for k, v in GOOD.items() if k != "output"}}},
    {"models": {"m": {**GOOD, "input": -1}}},
    {"models": {"m": {**GOOD, "input": "nan"}}},
    {"models": {"m": {**GOOD, "input": "abc"}}},
    {"models": {"m": {**GOOD, "input": True}}},
    {"models": {"m": {**GOOD, "source": None}}},  # a price needs its source
    {"models": {"m": {**GOOD, "as_of": None}}},  # a price needs its date
]


@pytest.mark.parametrize("bad", BAD_CONFIGS)
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(PriceConfigError):
        build_prices(bad, KNOWN)


def test_numbers_may_be_ints_floats_or_numeric_strings():
    data = {
        "models": {
            "a": {**GOOD, "input": 1, "output": 2.5},
            "b": {**GOOD, "input": "0.30", "output": "2.50"},
            "c": {"provider": "groq", "input": None, "output": None},  # unknown, no date needed
        }
    }
    table = build_prices(data, KNOWN)
    assert len(table) == 3
    assert table.get("gemini", "b").input_per_million == Decimal("0.30")
    assert not table.get("groq", "c").complete


def test_load_prices_from_a_file_converts_dates(tmp_path):
    file = tmp_path / "prices.yaml"
    file.write_text(
        "currency: USD\n"
        "models:\n"
        "  gem-x:\n"
        "    provider: gemini\n"
        "    input: 0.30\n"
        "    output: 2.50\n"
        "    as_of: 2026-12-01\n"
        "    source: https://example.com/pricing\n"
    )
    price = load_prices(KNOWN, file).get("gemini", "gem-x")
    assert price.as_of == "2026-12-01"
    assert price.input_per_million == Decimal("0.30")


def test_load_prices_missing_file(tmp_path):
    with pytest.raises(PriceConfigError):
        load_prices(KNOWN, tmp_path / "nope.yaml")


def test_load_prices_invalid_yaml(tmp_path):
    file = tmp_path / "prices.yaml"
    file.write_text("models: [unclosed")
    with pytest.raises(PriceConfigError):
        load_prices(KNOWN, file)


# ---------- the price table and the routing config agree ----------
ROUTES = {
    "models": {"gem-x": "gemini", "llama-x": "groq"},
    "groups": {
        "chain": [
            {"provider": "gemini", "model": "gem-x"},
            {"provider": "gemini", "model": "gem-y"},
        ]
    },
}


def test_routed_targets_cover_models_and_group_targets():
    router = build_router(ROUTES, KNOWN)
    assert routed_targets(router) == {
        ("gemini", "gem-x"),
        ("groq", "llama-x"),
        ("gemini", "gem-y"),
    }


def test_unpriced_routed_models_are_found_and_logged(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.usage")
    router = build_router(ROUTES, KNOWN)
    table = make_table()  # prices gem-x only
    assert unpriced_routed_models(table, router) == [
        ("gemini", "gem-y"),
        ("groq", "llama-x"),
    ]
    log_unpriced(table, router)
    assert any("gemini/gem-y" in m and "groq/llama-x" in m for m in caplog.messages)


def test_the_shipped_price_file_is_valid(monkeypatch):
    monkeypatch.setattr(settings, "prices_path", "")
    assert len(load_prices(KNOWN)) > 0


def test_every_routed_model_has_a_complete_price(monkeypatch):
    """Fails until app/model_prices.yaml has real prices for every model in
    app/model_routes.yaml. Add a price whenever you add a model."""
    monkeypatch.setattr(settings, "model_routes_path", "")
    monkeypatch.setattr(settings, "prices_path", "")
    missing = unpriced_routed_models(load_prices(KNOWN), load_router(KNOWN))
    assert not missing, f"models without a complete price in model_prices.yaml: {missing}"

@pytest.mark.parametrize(
    "cached, expected",
    [
        (None, "0.0001200000"),
        (0, "0.0001200000"),
        (40, "0.0000840000"),
        (100, "0.0000300000"),
    ],
)
def test_cached_input_cost(cached, expected):
    table = make_table(
        1,
        2,
        cached_input=0.1,
    )

    reported = TokenUsage(
        100,
        10,
        110,
        "provider",
        cached_tokens=cached,
    )

    cost = calculate_cost(
        table,
        "gemini",
        "gem-x",
        reported,
    )

    assert cost.priced
    assert cost.amount == Decimal(expected)


def test_estimated_usage_does_not_assume_cache_hits():
    table = make_table(1, 2, cached_input=0.1)

    reported = TokenUsage(
        100,
        10,
        110,
        "estimated",
    )

    cost = calculate_cost(
        table, "gemini", "gem-x", reported
    )

    assert cost.amount == Decimal("0.0001200000")


def test_missing_cached_price_returns_unknown_cost():
    reported = TokenUsage(
        100,
        10,
        110,
        "provider",
        cached_tokens=40,
    )

    cost = calculate_cost(
        make_table(),
        "gemini",
        "gem-x",
        reported,
    )

    assert not cost.priced
    assert cost.amount is None


@pytest.mark.parametrize("cached", [-1, 101])
def test_invalid_cached_count_returns_unknown_cost(cached):
    reported = TokenUsage(
        100,
        10,
        110,
        "provider",
        cached_tokens=cached,
    )

    cost = calculate_cost(
        make_table(cached_input=0.1),
        "gemini",
        "gem-x",
        reported,
    )

    assert not cost.priced
    assert cost.amount is None


def test_total_is_rounded_after_adding_raw_costs():
    table = make_table(
        "0.00005",
        "0.00005",
    )

    cost = calculate_cost(
        table,
        "gemini",
        "gem-x",
        usage(1, 1),
    )

    assert cost.amount == Decimal("0.0000000001")


@pytest.mark.parametrize(
    "cached_price",
    [-1, True, "nan", 2],
)
def test_invalid_cached_price_is_rejected(cached_price):
    with pytest.raises(PriceConfigError):
        make_table(
            1,
            2,
            cached_input=cached_price,
        )


def test_scheduled_pricing_changes_without_reloading(monkeypatch):
    from datetime import date

    table = make_table(
        0.75,
        3.75,
        cached_input=0.075,
        scheduled=[
            {
                "effective_from": "2027-01-01",
                "input": 1.50,
                "cached_input": 0.15,
                "output": 7.50,
            }
        ],
    )

    reported = TokenUsage(
        1000,
        500,
        1500,
        "provider",
        cached_tokens=400,
    )

    monkeypatch.setattr(
        pricing,
        "_utc_today",
        lambda: date(2026, 12, 31),
    )

    before = calculate_cost(
        table, "gemini", "gem-x", reported
    )

    monkeypatch.setattr(
        pricing,
        "_utc_today",
        lambda: date(2027, 1, 1),
    )

    after = calculate_cost(
        table, "gemini", "gem-x", reported
    )

    assert before.amount == Decimal("0.002355")
    assert after.amount == Decimal("0.004710")


def test_invalid_scheduled_date_is_rejected():
    with pytest.raises(PriceConfigError):
        make_table(
            scheduled=[
                {
                    "effective_from": "invalid-date",
                    "input": 1.5,
                    "cached_input": 0.15,
                    "output": 7.5,
                }
            ]
        )


def test_duplicate_scheduled_dates_are_rejected():
    period = {
        "effective_from": "2027-01-01",
        "input": 1.5,
        "cached_input": 0.15,
        "output": 7.5,
    }

    with pytest.raises(PriceConfigError):
        make_table(
            scheduled=[period, period]
        )