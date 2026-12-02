"""Manage gateway API keys.

Usage (from the project root, with the venv active and docker compose running):
  python -m scripts.manage_keys create --name "demo" --rate-limit 60 --budget 1.50
  python -m scripts.manage_keys list
  python -m scripts.manage_keys revoke --id <uuid>
"""
import argparse
import asyncio
import os
import uuid

import asyncpg
from dotenv import load_dotenv

from app.security import display_prefix, generate_api_key, hash_api_key

load_dotenv()


async def connect():
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Copy .env.example to .env first.")
    return await asyncpg.connect(url)


async def create(name: str, rate_limit: int, budget: float | None):
    if not name.strip():
        raise SystemExit("Error: API key name cannot be empty.")

    if rate_limit <= 0:
        raise SystemExit("Error: Rate limit must be greater than 0.")

    if budget is not None and budget < 0:
        raise SystemExit("Error: Daily budget cannot be negative.")
    raw = generate_api_key()
    conn = await connect()
    try:
        row = await conn.fetchrow(
            """
            INSERT INTO api_keys (name, key_prefix, key_hash, rate_limit_per_min, daily_budget_usd)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id
            """,
            name, display_prefix(raw), hash_api_key(raw), rate_limit, budget,
        )
    finally:
        await conn.close()
    print(f"Created key '{name}' (id: {row['id']})")
    print(f"API key (shown only once, copy it now): {raw}")


async def list_keys():
    conn = await connect()
    try:
        rows = await conn.fetch(
            "SELECT id, name, key_prefix, rate_limit_per_min, daily_budget_usd, created_at, revoked_at "
            "FROM api_keys ORDER BY created_at"
        )
    finally:
        await conn.close()
    if not rows:
        print("No keys yet.")
    for r in rows:
        status = "REVOKED" if r["revoked_at"] else "active"
        budget = r["daily_budget_usd"] if r["daily_budget_usd"] is not None else "none"
        print(f"{r['id']}  {r['name']:<20} {r['key_prefix']}...  "
              f"limit={r['rate_limit_per_min']}/min  budget={budget}  {status}")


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
    c.add_argument("--budget", type=float, default=None, help="daily budget in USD")

    sub.add_parser("list", help="list keys")

    r = sub.add_parser("revoke", help="revoke a key")
    r.add_argument("--id", required=True)

    args = p.parse_args()
    if args.cmd == "create":
        asyncio.run(create(args.name, args.rate_limit, args.budget))
    elif args.cmd == "list":
        asyncio.run(list_keys())
    else:
        asyncio.run(revoke(args.id))


if __name__ == "__main__":
    main()
