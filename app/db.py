"""Postgres connection pool, created once at startup and stored on app.state."""

from contextlib import asynccontextmanager

import asyncpg
from fastapi import FastAPI

from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create and close the PostgreSQL connection pool."""

    if not settings.database_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    app.state.db_pool = await asyncpg.create_pool(
        settings.database_url,
        min_size=1,
        max_size=10,
    )

    try:
        yield
    finally:
        await app.state.db_pool.close()