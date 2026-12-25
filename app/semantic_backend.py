"""Explicit test adapter for the existing pgvector store.

Never creates an embedding model or opens a production connection by itself.
The caller supplies a dedicated, migrated pool and controlled embedder.
"""
import asyncio

from app.semantic import POINTER_TYPE, SemanticHook
from app.config import settings


class PointerBackend:
    def __init__(self, pool, storage):
        self.pool = pool
        self.storage = storage

    @property
    def threshold(self):
        return self.storage.threshold

    def make_scope(self, *args, **kwargs):
        return self.storage.make_scope(*args, **kwargs)

    async def lookup(self, *args, **kwargs):
        return await self.storage.lookup(*args, **kwargs)

    async def store(self, *args, **kwargs):
        return await self.storage.store(*args, **kwargs)

    async def purge_pointers(self):
        # Never clear the entire table: offline evaluation rows are not gateway pointers.
        async with asyncio.timeout(5):
            result = await self.pool.execute(
                "DELETE FROM semantic_cache WHERE response->>'type' = $1", POINTER_TYPE,
            )
        return int(result.split()[-1])


async def build_test_semantic_backend(pool, embedder, *, revision, threshold=None,
                                      max_chars=None, timeout=None):
    # Optional numpy dependency stays outside the production import path.
    from app.semantic_cache import FailOpenSemanticCache, SemanticCache

    threshold = settings.semantic_threshold if threshold is None else threshold
    max_chars = settings.semantic_max_chars if max_chars is None else max_chars
    timeout = settings.semantic_timeout_seconds if timeout is None else timeout
    storage = SemanticCache(
        pool, embedder, threshold, expected_dim=embedder.dim,
        cache_version=revision, keep_prompt_text=False,
    )
    await storage.validate_schema()
    return SemanticHook(
        PointerBackend(pool, FailOpenSemanticCache(storage, lookup_timeout_s=timeout)),
        max_chars=max_chars, timeout=timeout,
    )
