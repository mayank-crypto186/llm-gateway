-- Runs once, the first time the Postgres volume is created.
-- Agree on this schema with Person A on the Day 1 call before changing it.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS api_keys (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name               TEXT        NOT NULL,
    key_prefix         TEXT        NOT NULL,           -- first chars of the key, safe to show in UIs/logs
    key_hash           TEXT        NOT NULL UNIQUE,    -- SHA-256 hex of the full key; never store the raw key
    rate_limit_per_min INTEGER     NOT NULL DEFAULT 60,
    daily_budget_usd   NUMERIC(10,4),                  -- NULL means no daily limit
    monthly_budget_usd NUMERIC(12,4),                  -- NULL means no monthly limit
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at         TIMESTAMPTZ                     -- NULL means active
);

CREATE INDEX IF NOT EXISTS idx_api_keys_active ON api_keys (key_hash) WHERE revoked_at IS NULL;
