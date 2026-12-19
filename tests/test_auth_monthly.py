"""Monthly limits on authenticated keys and the key management CLI."""
import argparse
import sys
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request

from app.auth import require_api_key
from app.security import hash_api_key
from scripts import manage_keys


@pytest.mark.parametrize("monthly", [Decimal("20"), None])
async def test_monthly_budget(app, fake_pool, valid_key, monthly):
    row = fake_pool.rows[hash_api_key(valid_key)]
    row["daily_budget_usd"] = Decimal("1.50")
    if monthly is not None:
        row["monthly_budget_usd"] = monthly
    request = Request({
        "type": "http", "app": app,
        "headers": [(b"authorization", f"Bearer {valid_key}".encode())],
    })
    key = await require_api_key(request)
    assert key.daily_budget_usd == Decimal("1.50")
    assert key.monthly_budget_usd == monthly


@pytest.mark.parametrize("args, expected", [
    ([], None), (["--monthly-budget", "20.1234"], Decimal("20.1234")),
])
def test_create_budgets(monkeypatch, args, expected):
    create = AsyncMock()
    monkeypatch.setattr(manage_keys, "create", create)
    monkeypatch.setattr(sys, "argv", ["manage_keys", "create", "--name", "demo",
                                      "--budget", "1.2345", *args])
    manage_keys.main()
    create.assert_awaited_once_with("demo", 60, Decimal("1.2345"), expected)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "bad"])
def test_invalid_money(value):
    with pytest.raises(argparse.ArgumentTypeError):
        manage_keys.parse_budget(value)


async def test_negative_monthly_budget(monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr(manage_keys, "connect", connect)
    with pytest.raises(SystemExit, match="Monthly budget"):
        await manage_keys.create("demo", 60, None, Decimal("-1"))
    connect.assert_not_called()


@pytest.mark.parametrize("monthly,value", [
    (False, "1000000"), (True, "100000000"), (False, "0.00001"),
    (True, "20.12345"), (True, "NaN"), (False, "Infinity"), (False, "-1"),
])
async def test_money_rejected_before_connect(monkeypatch, monthly, value):
    connect = AsyncMock()
    monkeypatch.setattr(manage_keys, "connect", connect)
    with pytest.raises(argparse.ArgumentTypeError):
        manage_keys.parse_budget(value, monthly=monthly)
    amounts = (None, Decimal(value)) if monthly else (Decimal(value), None)
    with pytest.raises(SystemExit):
        await manage_keys.create("demo", 60, *amounts)
    connect.assert_not_called()


@pytest.mark.parametrize("daily,monthly", [
    (Decimal("999999.9999"), Decimal("99999999.9999")),
    (Decimal("0.0000"), None),
])
async def test_create_persists_budget_parameters(monkeypatch, daily, monthly):
    db = AsyncMock()
    db.fetchrow.return_value = {"id": "fixture"}
    monkeypatch.setattr(manage_keys, "connect", AsyncMock(return_value=db))
    monkeypatch.setattr(manage_keys, "generate_api_key", lambda: "test-only-placeholder")
    await manage_keys.create("demo", 60, daily, monthly)
    db.fetchrow.assert_awaited_once()
    sql, name, _, digest, rate, stored_daily, stored_monthly = db.fetchrow.await_args.args
    assert "daily_budget_usd, monthly_budget_usd" in sql
    assert "VALUES ($1, $2, $3, $4, $5, $6)" in sql
    assert (name, digest, rate) == ("demo", hash_api_key("test-only-placeholder"), 60)
    assert (stored_daily, stored_monthly) == (daily, monthly)
    assert isinstance(stored_daily, Decimal)
    assert stored_monthly is None or isinstance(stored_monthly, Decimal)
    db.close.assert_awaited_once()


async def test_list_displays_nullable_monthly(monkeypatch, capsys):
    db = AsyncMock()
    db.fetch.return_value = [
        dict(id="fixture", name="demo", key_prefix="test", rate_limit_per_min=60,
             daily_budget_usd=Decimal("2.50"), monthly_budget_usd=value, revoked_at=None)
        for value in (None, Decimal("21.25"))
    ]
    monkeypatch.setattr(manage_keys, "connect", AsyncMock(return_value=db))
    await manage_keys.list_keys()
    output = capsys.readouterr().out
    assert "budget=2.50  monthly=none" in output
    assert "budget=2.50  monthly=21.25" in output
    db.close.assert_awaited_once()
