"""Soft daily and monthly spend limits, using UTC calendar periods.

The preflight estimate checks headroom without reserving funds. Concurrent
requests can overshoot a limit. Record only the final calculated USD amount.
"""
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal

from redis import exceptions as redis_errors

from app.redis_client import spend_key

log = logging.getLogger("gateway.budget")

# Coordination decision: match PR #33's ten decimal places, not the
# reference package's nine. Keep counters within the signed Redis integer range.
SCALE = 10
MAX_UNITS = 2**63 - 1
_OUTAGES = (redis_errors.ConnectionError, redis_errors.TimeoutError, ConnectionError, TimeoutError)
DAILY_TTL_S = 2 * 24 * 3600        # keep a day's counter for 2 days (clock skew, late reads)
MONTHLY_TTL_S = 40 * 24 * 3600


class BudgetStateError(ValueError):
    """A stored balance is invalid or settlement would exceed the counter range."""


_SETTLEMENT_ERRORS = _OUTAGES + (
    BudgetStateError,
    redis_errors.ReadOnlyError,
    redis_errors.OutOfMemoryError,
    redis_errors.NoPermissionError,
    redis_errors.ClusterDownError,
    redis_errors.InvalidResponse,
)


# GET distinguishes missing keys from incompatible Redis types. Keep balances
# as strings, including the return values: Lua numbers cannot represent int64.
# Both totals are validated before either SET (which also sets its expiry).
_COUNTERS = """
local maximum = ARGV[1]
local function valid(s)
    return (s == '0' or s:match('^[1-9][0-9]*$')) and
           (#s < #maximum or (#s == #maximum and s <= maximum))
end

local function add(a, b)
    local result, carry = '', 0
    for i = 0, math.max(#a, #b) - 1 do
        local x = i < #a and a:byte(#a - i) - 48 or 0
        local y = i < #b and b:byte(#b - i) - 48 or 0
        local sum = x + y + carry
        result = string.char(48 + sum % 10) .. result
        carry = math.floor(sum / 10)
    end
    return carry == 1 and '1' .. result or result
end

local values = {}
for i = 1, 2 do
    local current = redis.call('GET', KEYS[i]) or '0'
    if not valid(current) then return {'invalid'} end
    values[i] = current
    if ARGV[2] then
        values[i] = add(current, ARGV[2])
        if not valid(values[i]) then return {'overflow'} end
    end
end
if ARGV[2] then
    redis.call('SET', KEYS[1], values[1], 'EX', ARGV[3])
    redis.call('SET', KEYS[2], values[2], 'EX', ARGV[4])
end
return values
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_units(cost: Decimal | str | int) -> int:
    d = Decimal(str(cost))
    if not d.is_finite() or d < 0:
        raise ValueError("cost must be finite and nonnegative")
    if d > from_units(MAX_UNITS):
        raise ValueError("cost exceeds Redis integer range")
    return int(d.scaleb(SCALE).to_integral_value(rounding=ROUND_HALF_UP))


def from_units(n: int) -> Decimal:
    return Decimal(n).scaleb(-SCALE)


def _day_start(now: datetime) -> datetime:
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def next_day_start(now: datetime) -> datetime:
    return _day_start(now) + timedelta(days=1)


def next_month_start(now: datetime) -> datetime:
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    return datetime(year, month, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class BudgetDecision:
    allowed: bool
    reason: str | None                 # None, "daily", "monthly" or "unavailable"
    daily_spent: Decimal | None
    monthly_spent: Decimal | None
    daily_remaining: Decimal | None    # None when there is no daily limit (or unknown)
    monthly_remaining: Decimal | None
    reset_at: datetime | None          # when the exceeded budget resets (None if allowed)
    retry_after_s: int                 # seconds until reset_at (0 if allowed)


def zero_budget_decision(daily_limit, monthly_limit, now=None) -> BudgetDecision | None:
    if daily_limit != 0 and monthly_limit != 0:
        return None
    now = now or _utc_now()
    daily = daily_limit == 0
    reset = next_day_start(now) if daily else next_month_start(now)
    return BudgetDecision(
        False, "daily" if daily else "monthly", None, None,
        Decimal(0) if daily else None, Decimal(0) if monthly_limit == 0 else None,
        reset, max(1, math.ceil((reset - now).total_seconds())),
    )


class BudgetTracker:
    def __init__(self, client, clock=_utc_now):
        self._r = client
        self._clock = clock

    def _keys(self, api_key_id: str, now: datetime):
        return (spend_key(api_key_id, "d", now.strftime("%Y%m%d")),
                spend_key(api_key_id, "m", now.strftime("%Y%m")))

    async def spent(self, api_key_id: str) -> tuple[Decimal, Decimal]:
        """Return (spent today, spent this month) in USD."""
        return await self._counters(api_key_id, self._clock())

    async def _counters(
        self, api_key_id: str, now: datetime, units: int | None = None
    ) -> tuple[Decimal, Decimal]:
        dk, mk = self._keys(api_key_id, now)
        args = () if units is None else (units, DAILY_TTL_S, MONTHLY_TTL_S)
        command = (_COUNTERS, 2, dk, mk, MAX_UNITS, *args)
        try:
            if units is None:
                result = await self._r.eval(*command)
            else:
                # Bypass execute_command's retry loop for this non-idempotent
                # EVAL only. Leave the shared pool's retry settings untouched.
                pool = self._r.connection_pool
                conn = await pool.get_connection()
                try:
                    await conn.send_command("EVAL", *command)
                    result = await conn.read_response()
                finally:
                    await pool.release(conn)
        except redis_errors.ResponseError as exc:
            if str(exc).startswith("WRONGTYPE "):
                raise BudgetStateError("Invalid Redis spend counter type") from exc
            raise
        if result in (["invalid"], [b"invalid"]):
            raise BudgetStateError("Invalid Redis spend counter")
        if result in (["overflow"], [b"overflow"]):
            raise BudgetStateError("Redis spend counter overflow")
        daily, monthly = result
        return from_units(int(daily)), from_units(int(monthly))

    async def check(self, api_key_id: str, daily_limit: Decimal | None, monthly_limit: Decimal | None,
                    estimate: Decimal | str | int = 0) -> BudgetDecision:
        now = self._clock()
        est = Decimal(str(estimate))
        if not est.is_finite() or est < 0:
            raise ValueError("estimate must be finite and nonnegative")
        blocked = zero_budget_decision(daily_limit, monthly_limit, now)
        if blocked:
            return blocked
        daily_spent, monthly_spent = await self._counters(api_key_id, now)

        def remaining(limit, spent):
            return None if limit is None else max(Decimal(0), Decimal(str(limit)) - spent)

        reason = reset_at = None
        if daily_limit is not None and daily_spent + est >= Decimal(str(daily_limit)):
            reason, reset_at = "daily", next_day_start(now)
        elif monthly_limit is not None and monthly_spent + est >= Decimal(str(monthly_limit)):
            reason, reset_at = "monthly", next_month_start(now)

        retry = 0 if reset_at is None else max(1, math.ceil((reset_at - now).total_seconds()))
        return BudgetDecision(
            allowed=reason is None, reason=reason,
            daily_spent=daily_spent, monthly_spent=monthly_spent,
            daily_remaining=remaining(daily_limit, daily_spent),
            monthly_remaining=remaining(monthly_limit, monthly_spent),
            reset_at=reset_at, retry_after_s=retry,
        )

    async def record(self, api_key_id: str, cost: Decimal | str | int) -> tuple[Decimal, Decimal]:
        """Add a finished request's cost to today's and this month's totals. Returns the new totals."""
        return await self._counters(api_key_id, self._clock(), to_units(cost))


class FailOpenBudgetTracker:
    """Wraps a tracker so a Redis outage has a defined behavior instead of a crash.

    fail_open=True  (default): an outage lets requests through (availability over strictness).
    fail_open=False:           an outage blocks limited keys with reason "unavailable".
    A connectivity failure while recording is logged without retrying an
    ambiguous write. Caller validation and programming errors propagate.
    """

    def __init__(self, inner, fail_open: bool = True):
        self._inner = inner
        self._fail_open = fail_open

    async def check(self, api_key_id, daily_limit, monthly_limit, estimate=0) -> BudgetDecision:
        try:
            return await self._inner.check(api_key_id, daily_limit, monthly_limit, estimate)
        except BudgetStateError:
            log.error("Budget check denied due to invalid Redis spend counters")
            return BudgetDecision(False, "unavailable", None, None, None, None, None, 5)
        except (redis_errors.AuthenticationError, redis_errors.AuthorizationError):
            raise
        except _OUTAGES as exc:
            allow = self._fail_open or (daily_limit is None and monthly_limit is None)
            log.warning("budget tracker unavailable", extra={"error": type(exc).__name__, "fail_open": allow})
            return BudgetDecision(allow, None if allow else "unavailable",
                                  None, None, None, None, None, 0 if allow else 5)

    async def record(self, api_key_id, cost):
        try:
            return await self._inner.record(api_key_id, cost)
        except _SETTLEMENT_ERRORS as exc:
            reason = type(exc).__name__
        except redis_errors.ResponseError as exc:
            message = str(exc)
            if message.startswith(("MISCONF ", "NOREPLICAS ")):
                reason = message.split()[0]
            elif message.startswith(("ACL failure in script:",
                                     "The user executing the script can't run this command",
                                     "The user executing the script can't execute this command",
                                     "The user executing the script has no permissions")):
                reason = "script permission denied"
            else:
                raise
        log.error("Budget settlement unconfirmed after provider success; no retry (%s)", reason)
        return None

    async def spent(self, api_key_id):
        return await self._inner.spent(api_key_id)
