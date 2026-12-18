"""Price table and per-request cost.

Prices are USD per 1,000,000 tokens, loaded from app/model_prices.yaml.

Money is calculated using Decimal and rounded half-up to 10 decimal
places after calculating the unrounded total.

Cached input tokens are priced separately when provider-reported
cache metadata is available.

Scheduled prices become effective according to the current UTC date.

Unknown prices produce an unknown cost (None), never zero.
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

import yaml

from app.config import settings
from app.tokens import TokenUsage


logger = logging.getLogger("gateway.usage")

DEFAULT_PRICES_PATH = Path(__file__).with_name(
    "model_prices.yaml"
)

PER_TOKENS = Decimal(1_000_000)
PRECISION = Decimal("0.0000000001")


class PriceConfigError(ValueError):
    """The price table is missing or invalid."""


@dataclass(frozen=True)
class Price:
    provider: str
    model: str
    input_per_million: Decimal | None
    output_per_million: Decimal | None
    as_of: str | None = None
    source: str | None = None
    cached_input_per_million: Decimal | None = None

    @property
    def complete(self) -> bool:
        return (
            self.input_per_million is not None
            and self.output_per_million is not None
        )


def _utc_today() -> date:
    """Return the current UTC date for pricing selection."""

    return datetime.now(timezone.utc).date()


class PriceTable:
    def __init__(
        self,
        prices: dict[tuple[str, str], Price],
        scheduled: dict[
            tuple[str, str],
            list[tuple[date, Price]],
        ] | None = None,
    ):
        self._prices = prices
        self._scheduled = scheduled or {}

    def get(
        self,
        provider: str,
        model: str,
        *,
        on: date | None = None,
    ) -> Price | None:
        """Return the price applicable on the requested date."""

        key = (provider, model)

        active = self._prices.get(key)

        today = (
            on if on is not None
            else _utc_today()
        )

        for effective_from, price in self._scheduled.get(
            key,
            [],
        ):
            if effective_from <= today:
                active = price
            else:
                break

        return active

    def __len__(self) -> int:
        return len(self._prices)


@dataclass(frozen=True)
class Cost:
    amount: Decimal | None
    input_cost: Decimal | None
    output_cost: Decimal | None
    priced: bool
    usage_source: str


# ---------- Loading and validating the price table ----------


def _parse_price(
    value,
    where: str,
) -> Decimal | None:

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, str),
    ):
        raise PriceConfigError(
            f"{where} must be a number or null, "
            f"got {value!r}"
        )

    try:
        price = Decimal(
            str(value).strip()
        )

    except InvalidOperation:
        raise PriceConfigError(
            f"{where} is not a number: {value!r}"
        ) from None

    if not price.is_finite() or price < 0:
        raise PriceConfigError(
            f"{where} must be a finite number >= 0, "
            f"got {value!r}"
        )

    return price


def _text(value) -> str | None:

    if value is None:
        return None

    if isinstance(value, date):
        return value.isoformat()

    text = str(value).strip()

    return text or None


def _build_price(
    provider: str,
    model: str,
    entry: dict,
    where: str,
) -> Price:

    for key in ("input", "output"):

        if key not in entry:
            raise PriceConfigError(
                f"{where} is missing '{key}' "
                "(use null if the price is unknown)"
            )

    input_price = _parse_price(
        entry["input"],
        f"{where} input",
    )

    output_price = _parse_price(
        entry["output"],
        f"{where} output",
    )

    cached_price = _parse_price(
        entry.get("cached_input"),
        f"{where} cached_input",
    )

    if cached_price is not None:

        if (
            input_price is None
            or cached_price > input_price
        ):
            raise PriceConfigError(
                f"{where}: cached input price "
                "cannot exceed input price"
            )

    as_of = _text(
        entry.get("as_of")
    )

    source = _text(
        entry.get("source")
    )

    if any(
        value is not None
        for value in (
            input_price,
            output_price,
            cached_price,
        )
    ) and not (as_of and source):

        raise PriceConfigError(
            f"{where} has a price but no "
            "'as_of' date and 'source' URL"
        )

    return Price(
        provider=provider,
        model=model,
        input_per_million=input_price,
        output_per_million=output_price,
        as_of=as_of,
        source=source,
        cached_input_per_million=cached_price,
    )


def build_prices(
    data,
    known_providers: set[str],
) -> PriceTable:
    """Validate base and scheduled pricing configurations."""

    if not isinstance(data, dict):
        raise PriceConfigError(
            "Price config must be a mapping "
            "with a 'models' section"
        )

    currency = data.get(
        "currency",
        "USD",
    )

    if currency != "USD":
        raise PriceConfigError(
            f"Only USD is supported, got {currency!r}"
        )

    models = data.get("models")

    if not isinstance(models, dict) or not models:
        raise PriceConfigError(
            "'models' must be a non-empty mapping"
        )

    prices: dict[
        tuple[str, str],
        Price,
    ] = {}

    scheduled: dict[
        tuple[str, str],
        list[tuple[date, Price]],
    ] = {}

    for name, entry in models.items():

        name = str(name)
        where = f"Model '{name}'"

        if not isinstance(entry, dict):
            raise PriceConfigError(
                f"{where} must be a mapping"
            )

        provider = entry.get("provider")

        if (
            not isinstance(provider, str)
            or provider not in known_providers
        ):
            raise PriceConfigError(
                f"{where} uses unknown provider "
                f"{provider!r} "
                f"(known: {sorted(known_providers)})"
            )

        key = (provider, name)

        prices[key] = _build_price(
            provider,
            name,
            entry,
            where,
        )

        changes = entry.get(
            "scheduled",
            [],
        )

        if not isinstance(changes, list):
            raise PriceConfigError(
                f"{where} scheduled must be a list"
            )

        periods: list[
            tuple[date, Price]
        ] = []

        seen_dates: set[date] = set()

        for change in changes:

            if not isinstance(change, dict):
                raise PriceConfigError(
                    f"{where} scheduled entry "
                    "must be a mapping"
                )

            try:
                effective_from = date.fromisoformat(
                    str(
                        change.get(
                            "effective_from"
                        )
                    )
                )

            except ValueError:
                raise PriceConfigError(
                    f"{where} has an invalid "
                    "effective_from date"
                ) from None

            if effective_from in seen_dates:
                raise PriceConfigError(
                    f"{where} has duplicate "
                    "effective dates"
                )

            seen_dates.add(effective_from)

            for field in (
                "input",
                "output",
                "cached_input",
            ):
                if field not in change:
                    raise PriceConfigError(
                        f"{where} scheduled entry "
                        f"is missing '{field}'"
                    )

            scheduled_entry = {
                **change,
                "as_of": change.get(
                    "as_of",
                    entry.get("as_of"),
                ),
                "source": change.get(
                    "source",
                    entry.get("source"),
                ),
            }

            price = _build_price(
                provider,
                name,
                scheduled_entry,
                f"{where} effective {effective_from}",
            )

            periods.append(
                (effective_from, price)
            )

        scheduled[key] = sorted(
            periods,
            key=lambda period: period[0],
        )

    return PriceTable(
        prices,
        scheduled,
    )


def load_prices(
    known_providers: set[str],
    path: str | Path | None = None,
) -> PriceTable:
    """Load and validate the pricing YAML."""

    file = Path(
        path
        or settings.prices_path
        or DEFAULT_PRICES_PATH
    )

    try:
        data = yaml.safe_load(
            file.read_text(
                encoding="utf-8"
            )
        )

    except OSError as e:
        raise PriceConfigError(
            f"Cannot read price config {file}: {e}"
        ) from e

    except yaml.YAMLError as e:
        raise PriceConfigError(
            f"Price config {file} is not valid YAML: {e}"
        ) from e

    try:
        return build_prices(
            data,
            known_providers,
        )

    except PriceConfigError as e:
        raise PriceConfigError(
            f"{file}: {e}"
        ) from e


# ---------- Cost calculation ----------


_warned: set[
    tuple[str, str]
] = set()

_warned_cached: set[
    tuple[str, str]
] = set()


def _reset_for_tests() -> None:
    _warned.clear()
    _warned_cached.clear()


def _round(
    amount: Decimal,
) -> Decimal:

    return amount.quantize(
        PRECISION,
        rounding=ROUND_HALF_UP,
    )


def format_usd(
    amount: Decimal,
) -> str:
    """Return a fixed-point USD string with ten decimal places."""

    return format(
        _round(amount),
        "f",
    )


def calculate_cost(
    table: PriceTable,
    provider: str,
    model: str,
    usage: TokenUsage,
) -> Cost:
    """Calculate uncached input, cached input and output costs.

    The total is rounded only after adding the unrounded
    input and output costs.

    Estimated usage never assumes cache hits.
    """

    price = table.get(
        provider,
        model,
    )

    key = (provider, model)

    if (
        price is None
        or price.input_per_million is None
        or price.output_per_million is None
    ):

        if key not in _warned:

            _warned.add(key)

            logger.warning(
                "cost unavailable: no complete price "
                "for provider=%s model=%s "
                "(add it to model_prices.yaml)",
                provider,
                model,
            )

        return Cost(
            None,
            None,
            None,
            False,
            usage.source,
        )

    # Invalid token counts must not produce negative costs.
    if (
        type(usage.prompt_tokens) is not int
        or type(usage.completion_tokens) is not int
        or usage.prompt_tokens < 0
        or usage.completion_tokens < 0
    ):
        logger.warning(
            "cost unavailable: invalid token counts "
            "provider=%s model=%s",
            provider,
            model,
        )

        return Cost(
            None,
            None,
            None,
            False,
            usage.source,
        )

    # Only provider-reported cache hits receive discounts.
    cached = (
        usage.cached_tokens
        if (
            usage.source == "provider"
            and usage.cached_tokens is not None
        )
        else 0
    )

    if (
        type(cached) is not int
        or cached < 0
        or cached > usage.prompt_tokens
    ):

        logger.warning(
            "cost unavailable: invalid cached token count "
            "provider=%s model=%s",
            provider,
            model,
        )

        return Cost(
            None,
            None,
            None,
            False,
            usage.source,
        )

    cached_rate = price.cached_input_per_million

    if cached > 0 and cached_rate is None:

        if key not in _warned_cached:

            _warned_cached.add(key)

            logger.warning(
                "cost unavailable: missing cached input price "
                "provider=%s model=%s",
                provider,
                model,
            )

        return Cost(
            None,
            None,
            None,
            False,
            usage.source,
        )

    uncached = (
        usage.prompt_tokens - cached
    )

    # Calculate all amounts without intermediate rounding.
    raw_uncached_input = (
        Decimal(uncached)
        * price.input_per_million
        / PER_TOKENS
    )

    raw_cached_input = (
        Decimal(cached)
        * (
            cached_rate
            if cached_rate is not None
            else Decimal(0)
        )
        / PER_TOKENS
    )

    raw_input = (
        raw_uncached_input
        + raw_cached_input
    )

    raw_output = (
        Decimal(usage.completion_tokens)
        * price.output_per_million
        / PER_TOKENS
    )

    # Round the final total only after addition.
    total = _round(
        raw_input + raw_output
    )

    # Round individual components for reporting only.
    input_cost = _round(raw_input)
    output_cost = _round(raw_output)

    logger.info(
        "cost provider=%s model=%s usd=%s "
        "input_usd=%s output_usd=%s usage_source=%s",
        provider,
        model,
        format_usd(total),
        format_usd(input_cost),
        format_usd(output_cost),
        usage.source,
        extra={
            "provider": provider,
            "model": model,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cached_tokens": cached,
            "uncached_tokens": uncached,
            "cost_usd": format_usd(total),
            "input_usd": format_usd(input_cost),
            "output_usd": format_usd(output_cost),
            "usage_source": usage.source,
        },
    )

    return Cost(
        amount=total,
        input_cost=input_cost,
        output_cost=output_cost,
        priced=True,
        usage_source=usage.source,
    )


# ---------- Routing and pricing synchronization ----------


def routed_targets(
    router,
) -> set[tuple[str, str]]:
    """Return every provider/model target used by the router."""

    targets = {
        (provider, name)
        for name, provider in router.models.items()
    }

    for group in router.groups.values():

        targets.update(
            (target.provider, target.model)
            for target in group
        )

    return targets


def unpriced_routed_models(
    table: PriceTable,
    router,
) -> list[tuple[str, str]]:

    missing = []

    for provider, model in sorted(
        routed_targets(router)
    ):

        price = table.get(
            provider,
            model,
        )

        if price is None or not price.complete:
            missing.append(
                (provider, model)
            )

    return missing


def log_unpriced(
    table: PriceTable,
    router,
) -> None:

    missing = unpriced_routed_models(
        table,
        router,
    )

    if missing:
        logger.warning(
            "cost unavailable for routed models "
            "without a complete price: %s",
            ", ".join(
                f"{provider}/{model}"
                for provider, model in missing
            ),
        )