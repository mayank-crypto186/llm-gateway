-- Adds a monthly budget next to the existing daily one. Safe to run more than once.
-- PowerShell from the repository root, using the postgres service environment:
-- Get-Content -Raw db/migrations/002_monthly_budget.sql | docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS monthly_budget_usd NUMERIC(12,4);   -- NULL means no monthly limit
