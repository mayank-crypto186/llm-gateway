"""Price table and per-request cost.

Prices are USD per 1,000,000 tokens, loaded from app/model_prices.yaml. Money is
Decimal (never float), rounded half-up to 10 decimal places of a dollar.

A model without a complete price has an UNKNOWN cost (None), never zero: reporting
0 would let a budget silently undercount. Unknown prices are warned about once.
"""

import logging
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import yaml

from app.config import settings
from app.tokens import TokenUsage

logger = logging.getLogger("gateway.usage")

DEFAULT_PRICES_PATH = Path(__file__).with_name("model_prices.yaml")
PER_TOKENS = Decimal(1_000_000)
PRECISION = Decimal("0.0000000001")  # 10 decimal places of a dollar


class PriceConfigError(ValueError):
    """The price table is missing or invalid. Raised at startup."""


@dataclass(frozen=True)
class Price:
    provider: str
    model: str
    input_per_million: Decimal | None
    output_per_million: Decimal | None
    as_of: str | None = None
    source: str | None = None

    @property
    def complete(self) -> bool:
        return self.input_per_million is not None and self.output_per_million is not None


class PriceTable:
    def __init__(self, prices: dict[tuple[str, str], Price]):
        self._prices = prices

    def get(self, provider: str, model: str) -> Price | None:
        return self._prices.get((provider, model))

    def __len__(self) -> int:
        return len(self._prices)


@dataclass(frozen=True)
class Cost:
    amount: Decimal | None  # total in USD; None when the price is unknown
    input_cost: Decimal | None
    output_cost: Decimal | None
    priced: bool
    usage_source: str  # "provider" or "estimated": how much to trust the token counts


# ---------- loading and validating the table ----------
def _parse_price(value, where: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PriceConfigError(f"{where} must be a number or null, got {value!r}")
    try:
        price = Decimal(str(value).strip())
    except InvalidOperation:
        raise PriceConfigError(f"{where} is not a number: {value!r}") from None
    if not price.is_finite() or price < 0:
        raise PriceConfigError(f"{where} must be a finite number >= 0, got {value!r}")
    return price


def _text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):  # YAML turns 2026-12-01 into a date
        return value.isoformat()
    text = str(value).strip()
    return text or None


def build_prices(data, known_providers: set[str]) -> PriceTable:
    """Validate a parsed price config and build a PriceTable. Raises PriceConfigError."""
    if not isinstance(data, dict):
        raise PriceConfigError("Price config must be a mapping with a 'models' section")
    currency = data.get("currency", "USD")
    if currency != "USD":
        raise PriceConfigError(f"Only USD is supported, got {currency!r}")
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise PriceConfigError("'models' must be a non-empty mapping")

    prices: dict[tuple[str, str], Price] = {}
    for name, entry in models.items():
        name = str(name)
        where = f"Model '{name}'"
        if not isinstance(entry, dict):
            raise PriceConfigError(f"{where} must be a mapping")
        provider = entry.get("provider")
        if provider not in known_providers:
            raise PriceConfigError(
                f"{where} uses unknown provider {provider!r} (known: {sorted(known_providers)})"
            )
        for key in ("input", "output"):
            if key not in entry:
                raise PriceConfigError(
                    f"{where} is missing '{key}' (use null if the price is unknown)"
                )
        input_price = _parse_price(entry["input"], f"{where} input")
        output_price = _parse_price(entry["output"], f"{where} output")
        as_of = _text(entry.get("as_of"))
        source = _text(entry.get("source"))
        if (input_price is not None or output_price is not None) and not (as_of and source):
            raise PriceConfigError(f"{where} has a price but no 'as_of' date and 'source' URL")
        prices[(provider, name)] = Price(
            provider, name, input_price, output_price, as_of, source
        )
    return PriceTable(prices)


def load_prices(known_providers: set[str], path: str | Path | None = None) -> PriceTable:
    """Load the price YAML (settings.prices_path, else the default file)."""
    file = Path(path or settings.prices_path or DEFAULT_PRICES_PATH)
    try:
        data = yaml.safe_load(file.read_text(encoding="utf-8"))
    except OSError as e:
        raise PriceConfigError(f"Cannot read price config {file}: {e}") from e
    except yaml.YAMLError as e:
        raise PriceConfigError(f"Price config {file} is not valid YAML: {e}") from e
    try:
        return build_prices(data, known_providers)
    except PriceConfigError as e:
        raise PriceConfigError(f"{file}: {e}") from e


# ---------- cost ----------
_warned: set[tuple[str, str]] = set()


def _reset_for_tests() -> None:
    _warned.clear()


def _round(amount: Decimal) -> Decimal:
    return amount.quantize(PRECISION, rounding=ROUND_HALF_UP)


def format_usd(amount: Decimal) -> str:
    """A fixed-point string with 10 decimals (never scientific notation)."""
    return format(_round(amount), "f")


def calculate_cost(
    table: PriceTable, provider: str, model: str, usage: TokenUsage
) -> Cost:
    """Cost of one request: prompt tokens at the input price plus completion tokens at
    the output price. Unknown or incomplete prices give an unpriced Cost (no amount)."""
    price = table.get(provider, model)
    if price is None or not price.complete:
        key = (provider, model)
        if key not in _warned:
            _warned.add(key)
            logger.warning(
                "cost unavailable: no complete price for provider=%s model=%s "
                "(add it to model_prices.yaml)",
                provider,
                model,
            )
        return Cost(None, None, None, False, usage.source)

    input_cost = _round(
        Decimal(usage.prompt_tokens) * price.input_per_million / PER_TOKENS
    )
    output_cost = _round(
        Decimal(usage.completion_tokens) * price.output_per_million / PER_TOKENS
    )
    total = input_cost + output_cost
    logger.info(
        "cost provider=%s model=%s usd=%s input_usd=%s output_usd=%s usage_source=%s",
        provider,
        model,
        format_usd(total),
        format_usd(input_cost),
        format_usd(output_cost),
        usage.source,
    )
    return Cost(total, input_cost, output_cost, True, usage.source)


# ---------- keeping the price table and the routing config in sync ----------
def routed_targets(router) -> set[tuple[str, str]]:
    """Every (provider, model) the router can send a request to."""
    targets = {(provider, name) for name, provider in router.models.items()}
    for group in router.groups.values():
        targets.update((t.provider, t.model) for t in group)
    return targets


def unpriced_routed_models(table: PriceTable, router) -> list[tuple[str, str]]:
    missing = []
    for provider, model in sorted(routed_targets(router)):
        price = table.get(provider, model)
        if price is None or not price.complete:
            missing.append((provider, model))
    return missing


def log_unpriced(table: PriceTable, router) -> None:
    missing = unpriced_routed_models(table, router)
    if missing:
        logger.warning(
            "cost unavailable for routed models without a complete price: %s",
            ", ".join(f"{p}/{m}" for p, m in missing),
        )