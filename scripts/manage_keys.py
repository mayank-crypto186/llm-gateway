"""Manage gateway API keys.

Usage (from the project root, with the venv active and docker compose running):
  python -m scripts.manage_keys create --name "demo" --rate-limit 60 --budget 1.50 --monthly-budget 20
  python -m scripts.manage_keys list
  python -m scripts.manage_keys revoke --id <uuid>
"""
import argparse
import asyncio
import os
import uuid
from decimal import Decimal, InvalidOperation

import asyncpg
from dotenv import load_dotenv

from app.security import display_prefix, generate_api_key, hash_api_key

load_dotenv()


async def connect():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Copy .env.example to .env first.")
    return await asyncpg.connect(url)


def validate_budget(value: str | Decimal, *, monthly: bool = False) -> Decimal:
    label = "Monthly" if monthly else "Daily"
    maximum = Decimal("99999999.9999" if monthly else "999999.9999")
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Expected a USD amount.") from None
    if not amount.is_finite():
        raise ValueError(f"{label} budget must be finite.")
    if amount < 0:
        raise ValueError(f"{label} budget cannot be negative.")
    if amount > maximum:
        raise ValueError(f"{label} budget cannot exceed {maximum}.")
    if amount != amount.quantize(Decimal("0.0001")):
        raise ValueError(f"{label} budget supports at most four decimal places.")
    return amount


def parse_budget(value: str, *, monthly: bool = False) -> Decimal:
    try:
        return validate_budget(value, monthly=monthly)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


async def create(name: str, rate_limit: int, budget: Decimal | None, monthly_budget: Decimal | None = None):
    if not name.strip():
        raise SystemExit("Error: API key name cannot be empty.")

    if rate_limit <= 0:
        raise SystemExit("Error: Rate limit must be greater than 0.")

    try:
        if budget is not None:
            budget = validate_budget(budget)
        if monthly_budget is not None:
            monthly_budget = validate_budget(monthly_budget, monthly=True)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from None
    raw = generate_api_key()
    conn = await connect()
    try:
        row = await conn.fetchrow(
            """
            INSERT INTO api_keys (name, key_prefix, key_hash, rate_limit_per_min,
                                  daily_budget_usd, monthly_budget_usd)
            VALUES ($1, $2, $3, $4, $5, $6)
            RETURNING id
            """,
            name, display_prefix(raw), hash_api_key(raw), rate_limit, budget, monthly_budget,
        )
    finally:
        await conn.close()
    print(f"Created key '{name}' (id: {row['id']})")
    print(f"API key (shown only once, copy it now): {raw}")


async def list_keys():
    conn = await connect()
    try:
        rows = await conn.fetch(
            "SELECT id, name, key_prefix, rate_limit_per_min, daily_budget_usd, monthly_budget_usd, created_at, revoked_at "
            "FROM api_keys ORDER BY created_at"
        )
    finally:
        await conn.close()
    if not rows:
        print("No keys yet.")
    for r in rows:
        status = "REVOKED" if r["revoked_at"] else "active"
        budget = r["daily_budget_usd"] if r["daily_budget_usd"] is not None else "none"
        monthly = r["monthly_budget_usd"] if r["monthly_budget_usd"] is not None else "none"
        print(f"{r['id']}  {r['name']:<20} {r['key_prefix']}...  "
              f"limit={r['rate_limit_per_min']}/min  budget={budget}  monthly={monthly}  {status}")


async def revoke(key_id: str):
    try:
        key_id = uuid.UUID(key_id)
    except ValueError:
        raise SystemExit("Error: Invalid API key ID. Please provide a valid UUID.")

    conn = await connect()
    try:
        result = await conn.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE id = $1 AND revoked_at IS NULL", key_id
        )
    finally:
        await conn.close()
    print("Revoked." if result.endswith("1") else "No active key with that id.")


def main():
    p = argparse.ArgumentParser(description="Manage gateway API keys")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("create", help="create a new key")
    c.add_argument("--name", required=True)
    c.add_argument("--rate-limit", type=int, default=60, help="requests per minute")
    c.add_argument("--budget", type=parse_budget, default=None, help="daily budget in USD")
    c.add_argument("--monthly-budget", type=lambda s: parse_budget(s, monthly=True),
                   default=None, help="monthly budget in USD")

    sub.add_parser("list", help="list keys")

    r = sub.add_parser("revoke", help="revoke a key")
    r.add_argument("--id", required=True)

    args = p.parse_args()
    if args.cmd == "create":
        asyncio.run(create(args.name, args.rate_limit, args.budget, args.monthly_budget))
    elif args.cmd == "list":
        asyncio.run(list_keys())
    else:
        asyncio.run(revoke(args.id))


if __name__ == "__main__":
    main()
