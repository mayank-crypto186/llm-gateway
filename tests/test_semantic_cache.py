"""Database cases require the dedicated local disposable pgvector service."""
import asyncio
import json
import math
import os
import re
from contextlib import asynccontextmanager
from dataclasses import replace
from decimal import getcontext, localcontext
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import asyncpg
import numpy as np
import pytest

from app.semantic_cache import (
    FailOpenSemanticCache, LookupOutcome, SemanticCache, make_scope, normalize_prompt,
    prompt_hash, schema_sql, vector_literal,
)

DIM = 4


def unit(*xs):
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


def vec_with_cosine(c):
    """A unit vector whose cosine similarity with [1, 0, 0, 0] is exactly c."""
    return np.array([c, math.sqrt(1 - c * c), 0, 0], dtype=np.float32)


class StubEmbedder:
    """Maps known prompts to chosen vectors, so tests control similarity exactly and count embed calls."""

    dim = DIM
    name = "stub"

    def __init__(self, table):
        self.table, self.calls = table, 0

    async def embed(self, texts):
        self.calls += len(texts)
        key = lambda text: re.sub(r"[^a-z0-9 ]", "", text.lower())      # ignore case and punctuation
        return np.stack([self.table[key(t)] for t in texts])


def _connection_options(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in {"postgres", "postgresql"} or parsed.hostname != "127.0.0.1"
            or parsed.port != 55482 or parsed.username != "semantic_test"
            or parsed.path != "/semantic_cache_disposable" or not parsed.password
            or parsed.query or parsed.fragment):
        raise ValueError("Only the dedicated disposable semantic cache test service is allowed")
    return dict(host="127.0.0.1", port=55482, user="semantic_test",
                database="semantic_cache_disposable", password=unquote(parsed.password))


@pytest.fixture
async def empty_schema():
    url = os.environ.get("SEMANTIC_CACHE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Dedicated disposable pgvector test URL not configured")
    options = _connection_options(url)
    schema = "sc_test_" + uuid4().hex
    options.update(timeout=5, command_timeout=5)
    admin = await asyncpg.connect(**options)
    try:
        safe = await admin.fetchval("""
            SELECT current_database() = 'semantic_cache_disposable'
               AND current_user = 'semantic_test'
               AND EXISTS (SELECT FROM pg_extension WHERE extname = 'vector'
                           AND extnamespace = 'public'::regnamespace)
        """)
        if not safe:
            raise RuntimeError("Expected the dedicated database with pgvector preinstalled in public")
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            # The extension belongs to the disposable service, never to a test schema.
            async with admin.transaction():
                await admin.execute(f'SET LOCAL search_path = "{schema}", public')
                if await admin.fetchval("SELECT current_schema()") != schema:
                    raise RuntimeError("Test schema is not writable on the selected search path")
            yield dict(**options, server_settings={"search_path": f"{schema},public"})
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    finally:
        await admin.close(timeout=5)


def migration_body(sql):
    # The disposable service owns the already-installed extension.
    return sql.replace("CREATE EXTENSION IF NOT EXISTS vector;", "", 1)


@pytest.fixture
async def isolated_schema(empty_schema):
    schema = empty_schema["server_settings"]["search_path"].split(",")[0]

    async def verify_target(conn):
        owner = await conn.fetchval("""
            SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE c.oid = 'semantic_cache'::regclass
        """)
        if owner != schema:
            raise RuntimeError("Refusing access outside this test's schema")

    async with _pool(empty_schema) as pool:
        async with pool.acquire() as conn, conn.transaction():
            if await conn.fetchval("SELECT current_schema()") != schema:
                raise RuntimeError("Wrong test schema")
            await conn.execute(migration_body(schema_sql(DIM)))
    return dict(**empty_schema, setup=verify_target)


@asynccontextmanager
async def _pool(options):
    async with asyncio.timeout(10):
        connection_pool = await asyncpg.create_pool(**options, min_size=1, max_size=1)
    try:
        yield connection_pool
    finally:
        # asyncpg terminates outstanding connections if close is cancelled.
        async with asyncio.timeout(5):
            await connection_pool.close()


@pytest.fixture
async def pool(isolated_schema):
    async with _pool(isolated_schema) as pool:
        yield pool


K1, K2 = str(uuid4()), str(uuid4())


def scope_for(model, system=None, params=None):
    return make_scope(model, system, params, embedding_model="stub", cache_version="1")


@pytest.fixture
def embedder():
    return StubEmbedder({
        "what is the capital of france": unit(1, 0, 0, 0),
        "which city is the capital of france": vec_with_cosine(0.95),
        "what is the capital of spain": vec_with_cosine(0.80),
        "how do i bake bread": unit(0, 0, 1, 0),
    })


@pytest.fixture
def cache(pool, embedder):
    return SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.90, ttl_s=60)


RESPONSE = {"choices": [{"message": {"role": "assistant", "content": "Paris"}}]}
Q = "What is the capital of France?"
SCOPE = scope_for("llama", None, {"temperature": 0})


async def rows(pool):
    return await pool.fetch("SELECT * FROM semantic_cache ORDER BY id")


async def test_miss_on_an_empty_cache(cache):
    r = await cache.lookup(K1, SCOPE, Q)
    assert r.hit is None and r.best_score is None
    assert r.embedding is not None


async def test_store_then_exact_prompt_hits(cache):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    r = await cache.lookup(K1, SCOPE, Q)
    assert r.hit is not None
    assert r.hit.response == RESPONSE
    assert r.hit.score == pytest.approx(1.0, abs=1e-4)


async def test_similar_prompt_above_the_threshold_hits(cache):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    r = await cache.lookup(K1, SCOPE, "Which city is the capital of France?")
    assert r.hit is not None and r.hit.score == pytest.approx(0.95, abs=1e-3)


async def test_prompt_below_the_threshold_misses_but_reports_the_score(cache):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    r = await cache.lookup(K1, SCOPE, "What is the capital of Spain?")
    assert r.hit is None
    assert r.best_score == pytest.approx(0.80, abs=1e-3)            # a near miss, useful for tuning the threshold


async def test_threshold_is_what_decides(pool, embedder):
    strict = SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.97)
    await strict.store(K1, SCOPE, Q, RESPONSE)
    assert (await strict.lookup(K1, SCOPE, "Which city is the capital of France?")).hit is None


async def test_namespaces_never_share_entries(cache):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    assert (await cache.lookup(K2, SCOPE, Q)).hit is None        # another key must not see it
    assert (await cache.lookup(K1, SCOPE, Q)).hit is not None


async def test_different_scopes_never_share_entries(cache):
    await cache.store(K1, scope_for("llama", None, {"temperature": 0}), Q, RESPONSE)
    assert (await cache.lookup(K1, scope_for("other-model", None, {"temperature": 0}), Q)).hit is None
    assert (await cache.lookup(K1, scope_for("llama", "Answer in French.", {"temperature": 0}), Q)).hit is None


async def test_the_closest_entry_wins(pool, embedder):
    cache = SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.5)
    await cache.store(K1, SCOPE, "What is the capital of Spain?", {"answer": "Madrid"})
    await cache.store(K1, SCOPE, "Which city is the capital of France?", {"answer": "Paris"})
    r = await cache.lookup(K1, SCOPE, Q)
    assert r.hit.response == {"answer": "Paris"}                            # 0.95 beats 0.80


async def test_expired_entries_are_not_served_and_can_be_purged(pool, embedder):
    cache = SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.9, ttl_s=60)
    await cache.store(K1, SCOPE, Q, RESPONSE)
    assert (await cache.lookup(K1, SCOPE, Q)).hit is not None
    await pool.execute("UPDATE semantic_cache SET expires_at = now() WHERE namespace = $1", K1)
    assert (await cache.lookup(K1, SCOPE, Q)).hit is None
    assert await cache.purge_expired() == 1
    assert await rows(pool) == []


async def test_hits_are_counted(cache, pool):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    for _ in range(3):
        await cache.lookup(K1, SCOPE, Q)
    [row] = await rows(pool)
    assert row["hit_count"] == 3 and row["last_hit_at"] is not None


async def test_storing_the_same_prompt_twice_refreshes_instead_of_duplicating(cache, pool):
    first = await cache.store(K1, SCOPE, Q, {"answer": "old"})
    second = await cache.store(K1, SCOPE, Q, {"answer": "new"})
    assert first == second
    [row] = await rows(pool)
    assert json.loads(row["response"]) == {"answer": "new"}


async def test_oldest_entries_are_evicted_beyond_the_namespace_cap(pool, embedder):
    cache = SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.9, max_entries_per_namespace=2)
    for prompt in ["what is the capital of france", "what is the capital of spain", "how do i bake bread"]:
        await cache.store(K1, SCOPE, prompt, {"p": prompt})
    kept = [json.loads(r["response"])["p"] for r in await rows(pool)]
    assert kept == ["what is the capital of spain", "how do i bake bread"]     # the oldest was dropped
    await cache.store(K2, SCOPE, "what is the capital of france", {"p": "x"})
    assert len(await rows(pool)) == 3                                           # the cap is per namespace


async def test_prompt_text_is_not_stored_by_default(cache, pool):
    await cache.store(K1, SCOPE, Q, RESPONSE)
    [row] = await rows(pool)
    assert row["prompt_text"] is None and len(row["prompt_hash"]) == 64


async def test_prompt_text_is_stored_when_asked(pool, embedder):
    cache = SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=0.9, keep_prompt_text=True)
    await cache.store(K1, SCOPE, "  What is the   capital of France? ", RESPONSE)
    [row] = await rows(pool)
    assert row["prompt_text"] == "  What is the   capital of France? "


async def test_lookup_embedding_can_be_reused_for_store(cache, embedder):
    miss = await cache.lookup(K1, SCOPE, "How do I bake bread?")
    assert embedder.calls == 1
    await cache.store(K1, SCOPE, "How do I bake bread?", RESPONSE, embedding=miss.embedding)
    assert embedder.calls == 1                                              # no second embedding
    assert (await cache.lookup(K1, SCOPE, "How do I bake bread?")).hit is not None


def test_invalid_threshold_is_rejected(embedder):
    pool = None
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            SemanticCache(pool, embedder, cache_version="1", expected_dim=DIM, threshold=bad)


# ---------- fail-open behavior ----------

def fake_cache(embedder, *, error=None, rows=(), timeout=.25):
    pool = AsyncMock()
    pool.fetchval.return_value = DIM
    pool.fetch.return_value = rows
    pool.fetch.side_effect = error
    inner = SemanticCache(pool, embedder, .9, expected_dim=DIM, cache_version="1")
    return pool, FailOpenSemanticCache(inner, lookup_timeout_s=timeout)


async def test_a_broken_cache_is_a_miss_not_an_error(embedder, caplog):
    pool, cache = fake_cache(embedder)
    pool.fetchval.side_effect = ConnectionError("database down")
    pool.execute.side_effect = ConnectionError("database down")
    r = await cache.lookup(K1, SCOPE, Q)
    assert r.hit is None and r.embedding is None and r.outcome == LookupOutcome.UNAVAILABLE
    assert await cache.store(K1, SCOPE, Q, RESPONSE) is None
    assert await cache.purge_expired() == 0
    assert "purge unconfirmed" in caplog.text
    assert "database down" not in caplog.text and Q not in caplog.text


async def hang(*args):
    await asyncio.Event().wait()


async def test_a_slow_cache_times_out_into_a_miss(embedder):
    pool, cache = fake_cache(embedder, error=hang, timeout=.05)
    async with asyncio.timeout(1):
        r = await cache.lookup(K1, SCOPE, Q)
    assert r.outcome == LookupOutcome.UNAVAILABLE and r.embedding is None
    pool.fetch.assert_awaited_once()
    assert await cache.store(K1, SCOPE, Q, RESPONSE, embedding=r.embedding) is None
    assert embedder.calls == 1 and not pool.acquire.called


async def test_the_wrapper_passes_through_when_healthy(cache):
    wrapped = FailOpenSemanticCache(cache)
    await wrapped.store(K1, SCOPE, Q, RESPONSE)
    assert (await wrapped.lookup(K1, SCOPE, Q)).hit is not None


# ---------- helpers ----------

def test_scope_ignores_key_order_but_not_values():
    a = scope_for("m", "sys", {"temperature": 0, "top_p": 1})
    assert a == scope_for("m", "sys", {"top_p": 1, "temperature": 0})
    assert a.digest != scope_for("m", "sys", {"temperature": 0.7, "top_p": 1}).digest
    assert a.digest != scope_for("m2", "sys", {"temperature": 0, "top_p": 1}).digest
    assert scope_for("m") == scope_for("m", None, {})


def test_normalize_prompt_collapses_whitespace():
    assert normalize_prompt("  a \n b\t c ") == "a b c"


def test_vector_literal_format():
    assert vector_literal(np.array([1, 0.5, -0.25]), 3) == "[1,0.5,-0.25]"


@pytest.mark.parametrize("scale", [1e-300, 1e-30, 1e30, 1e300])
def test_extreme_vector_cosine_after_serialization(scale):
    def encoded(values):
        literal = vector_literal(np.array(values, dtype=float) * scale, DIM)
        return np.array(json.loads(literal), dtype=np.float32)

    a = encoded([1, .5, 0, 0])
    for values, expected in [([1, .5, 0, 0], 1), ([-.5, 1, 0, 0], 0),
                             ([-1, -.5, 0, 0], -1)]:
        b = encoded(values)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            score = float(a @ b) / math.sqrt(float(a @ a) * float(b @ b))
        assert math.isfinite(score)
        assert score == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("scale", [1e-300, 1e-30, 1e30, 1e300])
async def test_pgvector_extreme_cosine(cache, embedder, scale):
    embedder.table["aligned"] = np.array([scale, scale, 0, 0])
    embedder.table["orthogonal"] = np.array([-scale, scale, 0, 0])
    await cache.store(K1, SCOPE, "stored", RESPONSE, embedding=embedder.table["aligned"])
    aligned = await cache.lookup(K1, SCOPE, "aligned")
    assert aligned.hit is not None and aligned.hit.score == pytest.approx(1, abs=1e-6)
    orthogonal = await cache.lookup(K1, SCOPE, "orthogonal")
    assert orthogonal.outcome == LookupOutcome.MISS
    assert orthogonal.best_score == pytest.approx(0, abs=1e-6)


def test_migration_file_matches_the_schema_in_code():
    sql = (Path(__file__).resolve().parents[1] / "db/migrations/003_semantic_cache.sql").read_text()
    assert sql == schema_sql(384)


async def test_wrong_database_dimension_stops_lookup_and_store(embedder):
    class WrongPool:
        async def fetchval(self, query):
            return 384

    cache = SemanticCache(WrongPool(), embedder, .9, cache_version="1", expected_dim=DIM)
    with pytest.raises(ValueError, match="dimension mismatch"):
        await cache.lookup(K1, SCOPE, Q)
    with pytest.raises(ValueError, match="dimension mismatch"):
        await cache.store(K1, SCOPE, Q, RESPONSE)


async def test_external_cancellation_reaches_lookup(embedder):
    started = asyncio.Event()
    stopped = asyncio.Event()

    class Waiting:
        async def lookup(self, *args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

    _, cache = fake_cache(embedder, error=Waiting().lookup)
    task = asyncio.create_task(cache.lookup(K1, SCOPE, Q))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()


def test_valid_disposable_target_only():
    options = _connection_options("postgresql://semantic_test:dummy@127.0.0.1:55482/semantic_cache_disposable")
    assert options["port"] == 55482 and options["database"] == "semantic_cache_disposable"


@pytest.mark.parametrize("url", [
    "postgresql://localhost/project", "postgres://semantic_test@127.0.0.1:5432/semantic_cache_disposable",
    "postgres://semantic_test@127.0.0.1:55482/project",
    "postgres://semantic_test@example.org:55482/semantic_cache_disposable",
    "postgres://semantic_test@127.0.0.1:55482/semantic_cache_disposable?host=example.org",
])
def test_unsafe_database_rejected(url):
    with pytest.raises(ValueError):
        _connection_options(url.replace("@", ":dummy@"))


@pytest.mark.parametrize("field", ["embedding_model", "cache_version", "normalization_version"])
def test_model_and_format_compatibility(field):
    args = dict(embedding_model="stub", cache_version="1", normalization_version="ws-v1")
    original = make_scope("m", **args)
    args[field] = "other"
    assert make_scope("m", **args).digest != original.digest


@pytest.mark.parametrize("namespace", ["", "shared", "gw_example", "customer-a"])
async def test_namespace_requires_key_uuid(namespace, embedder):
    cache = SemanticCache(None, embedder, .9, cache_version="1", expected_dim=DIM)
    with pytest.raises(ValueError):
        await cache.lookup(namespace, SCOPE, Q)
    with pytest.raises(ValueError):
        await cache.store(namespace, SCOPE, Q, RESPONSE)
    assert embedder.calls == 0


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf")])
async def test_invalid_settings(bad, embedder):
    for field in ("threshold", "expected_dim", "ttl_s", "max_entries_per_namespace"):
        options = dict(threshold=.9, expected_dim=DIM)
        options[field] = bad
        with pytest.raises(ValueError):
            SemanticCache(None, embedder, cache_version="1", **options)
    cache = SemanticCache(None, embedder, .9, cache_version="1", expected_dim=DIM)
    with pytest.raises(ValueError):
        await cache.store(K1, SCOPE, Q, RESPONSE, ttl_s=bad)
    with pytest.raises(ValueError):
        await cache.purge_expired(bad)
    with pytest.raises(ValueError):
        FailOpenSemanticCache(cache, lookup_timeout_s=bad)
    with pytest.raises(ValueError):
        schema_sql(bad)


@pytest.mark.parametrize("vec", [
    np.zeros(4), np.ones(3), np.ones((1, 4)), np.ones((2, 2)),
    [1, 0, np.nan, 0], [1, np.inf, 0, 0], [1, 0, 0, -np.inf],
])
async def test_invalid_vectors_rejected_before_sql(embedder, vec):
    cache = SemanticCache(None, embedder, .9, cache_version="1", expected_dim=DIM)
    with pytest.raises(ValueError):
        await cache.store(K1, SCOPE, Q, RESPONSE, embedding=vec)
    embedder.table["what is the capital of france"] = vec
    with pytest.raises(ValueError):
        await cache.lookup(K1, SCOPE, Q)


async def test_invalid_batch_and_day1_dimension(embedder):
    from app.embeddings import HashingEmbedder
    with pytest.raises(ValueError):
        SemanticCache(None, HashingEmbedder(), .9, expected_dim=384, cache_version="1")

    async def wrong_batch(texts):
        return np.ones((2, DIM))
    embedder.embed = wrong_batch
    with pytest.raises(ValueError):
        await SemanticCache(None, embedder, .9, cache_version="1", expected_dim=DIM).lookup(K1, SCOPE, Q)


@pytest.mark.parametrize("error", [asyncio.CancelledError, TypeError, ValueError, asyncpg.UndefinedTableError])
async def test_unexpected_failures_propagate(error, embedder):
    pool, wrapper = fake_cache(embedder)
    pool.fetchval.side_effect = error()
    pool.execute.side_effect = error()
    with pytest.raises(error):
        await wrapper.lookup(K1, SCOPE, Q)
    with pytest.raises(error):
        await wrapper.store(K1, SCOPE, Q, RESPONSE)
    with pytest.raises(error):
        await wrapper.purge_expired()


async def test_schema_dimensions(pool, cache):
    await cache.validate_schema()
    from app.embeddings import HashingEmbedder
    other = SemanticCache(pool, HashingEmbedder(dim=384), .9, expected_dim=384, cache_version="1")
    with pytest.raises(ValueError, match="dimension mismatch"):
        await other.validate_schema()


async def test_near_identical_vectors_do_not_replace_distinct_prompts(cache, pool):
    first = await cache.store(K1, SCOPE, Q, RESPONSE)
    second = await cache.store(K1, SCOPE, "different", {"answer": "different"},
                               embedding=vec_with_cosine(.9999))
    assert first != second
    assert (await cache.lookup(K1, SCOPE, Q)).hit.response == RESPONSE
    assert len(await rows(pool)) == 2


async def test_expired_rows_do_not_evict_live_rows(pool, embedder):
    cache = SemanticCache(pool, embedder, .9, cache_version="1", expected_dim=DIM, max_entries_per_namespace=2)
    first = await cache.store(K1, SCOPE, Q, RESPONSE)
    expired = await cache.store(K1, SCOPE, "How do I bake bread?", RESPONSE)
    await pool.execute("UPDATE semantic_cache SET expires_at = now() WHERE id = $1", expired)
    last = await cache.store(K1, SCOPE, "What is the capital of Spain?", RESPONSE)
    assert [row["id"] for row in await rows(pool)] == [first, last]


def bounded_concurrency(test):
    @wraps(test)
    async def run(*args, **kwargs):
        async with asyncio.timeout(30):
            return await test(*args, **kwargs)
    return run


@pytest.mark.parametrize("case", ["duplicate", "distinct", "capacity", "isolation"])
@bounded_concurrency
async def test_simultaneous_stores_on_separate_connections(case, pool, isolated_schema, embedder):
    cap = 1 if case in {"capacity", "isolation"} else 2
    barrier = asyncio.Barrier(2)

    async def write(db, ns, text):
        cache = SemanticCache(db, embedder, .9, cache_version="1", expected_dim=DIM, max_entries_per_namespace=cap)
        await barrier.wait()
        return await cache.store(ns, SCOPE, text, {"prompt_id": ns}, embedding=unit(1, 0, 0, 0))

    async with _pool(isolated_schema) as other:
        assert await pool.fetchval("SELECT pg_backend_pid()") != await other.fetchval("SELECT pg_backend_pid()")
        ns = K2 if case == "isolation" else K1
        text = "first prompt" if case == "duplicate" else "second prompt"
        async with asyncio.TaskGroup() as group:
            first = group.create_task(write(pool, K1, "first prompt"))
            second = group.create_task(write(other, ns, text))
        a, b = first.result(), second.result()
    stored = await rows(pool)
    assert (a == b) == (case == "duplicate")
    assert len(stored) == (1 if case in {"duplicate", "capacity"} else 2)
    assert {row["namespace"] for row in stored} == {K1, ns}
    assert all(json.loads(row["response"])["prompt_id"] == row["namespace"] for row in stored)


@pytest.mark.parametrize("a,b", [
    ("  ordinary   prose ", "ordinary prose"),
    ("if ok:\n    send()\nlog()", "if ok:\n    send()\n    log()"),
    ("items:\n  key: value", "items:\nkey: value"),
    ('say "two  spaces"', 'say "two spaces"'),
])
def test_lossless_identity(a, b):
    assert normalize_prompt(a) == normalize_prompt(b)
    assert prompt_hash(a) != prompt_hash(b)
    assert prompt_hash(a) == prompt_hash(a.encode().decode())


async def test_lookup_uses_normalized_text_but_original_identity(embedder):
    pool, cache = fake_cache(embedder)
    embedder.embed = AsyncMock(return_value=np.ones((1, DIM)))
    prompt = "  ordinary   prose "
    miss = await cache.lookup(K1, SCOPE, prompt)
    assert miss.outcome == LookupOutcome.MISS and miss.embedding is not None
    embedder.embed.assert_awaited_once_with(["ordinary prose"])
    assert pool.fetch.await_args.args[-1] == prompt_hash(prompt)


async def test_cache_owned_scope_rejects_model_or_revision_mismatch(embedder):
    embedder.name = "BAAI/bge-small-en-v1.5"
    _, cache = fake_cache(embedder)
    scope = cache.make_scope("m", "sys", {"temperature": 0})
    assert scope == make_scope("m", "sys", {"temperature": 0}, embedding_model=embedder.name, cache_version="1")
    other = StubEmbedder({})
    other.name = "sentence-transformers/all-MiniLM-L6-v2"
    _, other_cache = fake_cache(other)
    revised = SemanticCache(None, embedder, .9, expected_dim=DIM, cache_version="2")
    for incompatible in (other_cache, revised):
        with pytest.raises(ValueError, match="scope"):
            await incompatible.lookup(K1, scope, Q)
        with pytest.raises(ValueError, match="scope"):
            await incompatible.store(K1, scope, Q, RESPONSE)
    assert other.calls == embedder.calls == 0


def candidate(score, exact=False):
    return dict(score=score, exact=exact, id=1, response=RESPONSE, created_at=None, age_s=1)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -1.01, 1.01])
async def test_bad_database_score_is_visible(embedder, score):
    pool, cache = fake_cache(embedder, rows=[candidate(score)])
    with pytest.raises(ValueError, match="cosine"):
        await cache.lookup(K1, SCOPE, Q)
    pool.execute.assert_not_awaited()


@pytest.mark.parametrize("gap,expected", [(0, False), (5e-7, False), (2e-6, True)])
async def test_tolerance_for_ambiguous_best_match(embedder, gap, expected):
    pool, cache = fake_cache(embedder, rows=[candidate(.95), candidate(.95 - gap)])
    result = await cache.lookup(K1, SCOPE, Q)
    assert (result.hit is not None) == expected
    assert result.best_score == .95
    assert pool.execute.await_count == int(expected)


@pytest.mark.parametrize("error", [ConnectionError, TimeoutError, asyncpg.ConnectionDoesNotExistError,
                                   asyncpg.ConnectionFailureError, asyncpg.ClientCannotConnectError,
                                   asyncpg.CannotConnectNowError, asyncpg.TooManyConnectionsError,
                                   asyncpg.AdminShutdownError])
async def test_transport_failure_after_embedding_does_not_reembed(embedder, error):
    pool, cache = fake_cache(embedder, error=error())
    miss = await cache.lookup(K1, SCOPE, Q)
    assert miss.outcome == LookupOutcome.UNAVAILABLE and miss.embedding is None
    assert await cache.store(K1, SCOPE, Q, RESPONSE, embedding=miss.embedding) is None
    assert embedder.calls == 1 and not pool.acquire.called


@pytest.mark.parametrize("error", [asyncpg.ProtocolViolationError, asyncpg.ConnectionRejectionError,
                                   asyncpg.PostgresConnectionError, asyncpg.TransactionResolutionUnknownError])
async def test_non_transport_database_errors_visible_on_read(embedder, error):
    _, cache = fake_cache(embedder, error=error())
    with pytest.raises(error):
        await cache.lookup(K1, SCOPE, Q)


@pytest.mark.parametrize("error", [TimeoutError, ConnectionError, TypeError])
async def test_embedding_errors_are_not_database_outages(embedder, error):
    pool, cache = fake_cache(embedder)
    embedder.embed = AsyncMock(side_effect=error())
    with pytest.raises(error):
        await cache.lookup(K1, SCOPE, Q)
    with pytest.raises(error):
        await cache.store(K1, SCOPE, Q, RESPONSE)
    pool.fetchval.assert_not_awaited()


async def test_ambiguous_write_not_replayed(embedder, caplog):
    pool, cache = fake_cache(embedder)
    connection = MagicMock()
    connection.execute = AsyncMock()
    connection.fetchval = AsyncMock(return_value=1)
    connection.transaction.return_value.__aexit__.side_effect = asyncpg.TransactionResolutionUnknownError(
        "private details"
    )
    pool.acquire = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    assert await cache.store(K1, SCOPE, Q, RESPONSE) is None
    connection.fetchval.assert_awaited_once()
    pool.acquire.assert_called_once()
    assert "write unconfirmed" in caplog.text and "private details" not in caplog.text


@pytest.mark.parametrize("failure", [hang, ConnectionError(), asyncpg.NumericValueOutOfRangeError()])
async def test_stats_outage_preserves_selected_snapshot(embedder, failure, caplog):
    pool, cache = fake_cache(embedder, rows=[candidate(1.0000001)], timeout=.05)
    pool.execute.side_effect = failure
    result = await cache.lookup(K1, SCOPE, Q)
    assert result.outcome == LookupOutcome.HIT and result.hit.response == RESPONSE
    assert result.hit.score == 1 and "statistics" in caplog.text
    pool.execute.assert_awaited_once()


def test_upper_bounds(embedder):
    for field, bad in [("ttl_s", 365 * 86400 + 1), ("max_entries_per_namespace", 1_000_001)]:
        with pytest.raises(ValueError):
            SemanticCache(None, embedder, .9, expected_dim=DIM, cache_version="1", **{field: bad})
    with pytest.raises(ValueError):
        schema_sql(16_001)


async def test_distinct_exact_identities_and_ambiguous_third_prompt(cache, embedder, pool):
    for text in ("first", "second", "third"):
        embedder.table[text] = unit(1, 0, 0, 0)
    # Identical normalized text and vectors, different original bytes.
    a, b = "first", " first "
    await cache.store(K1, SCOPE, a, {"answer": "A"})
    await cache.store(K1, SCOPE, b, {"answer": "B"})
    assert (await cache.lookup(K1, SCOPE, a)).hit.response == {"answer": "A"}
    assert (await cache.lookup(K1, SCOPE, b)).hit.response == {"answer": "B"}
    miss = await cache.lookup(K1, SCOPE, "third")
    assert miss.outcome == LookupOutcome.MISS and miss.best_score == pytest.approx(1)
    assert [r["hit_count"] for r in await rows(pool)] == [1, 1]


async def test_exact_priority_is_scoped(cache):
    await cache.store(K1, SCOPE, Q, RESPONSE, embedding=unit(0, 1, 0, 0))
    await cache.store(K1, SCOPE, "other", {"answer": "wrong"}, embedding=unit(1, 0, 0, 0))
    result = await cache.lookup(K1, SCOPE, Q)
    assert result.hit.response == RESPONSE and result.hit.score == pytest.approx(0)
    assert (await cache.lookup(K2, SCOPE, Q)).hit is None
    assert (await cache.lookup(K1, scope_for("other"), Q)).hit is None


async def test_refresh_clears_raw_text(cache, embedder, pool):
    opt_in = SemanticCache(pool, embedder, .9, expected_dim=DIM, cache_version="1", keep_prompt_text=True)
    entry = await opt_in.store(K1, SCOPE, Q, RESPONSE)
    assert (await rows(pool))[0]["prompt_text"] == Q
    assert await cache.store(K1, SCOPE, Q, RESPONSE) == entry
    assert (await rows(pool))[0]["prompt_text"] is None


@pytest.mark.parametrize("other_namespace", [False, True], ids=["same-key", "independent-key"])
@bounded_concurrency
async def test_namespace_lock_contention(isolated_schema, pool, embedder, other_namespace):
    async with _pool(isolated_schema) as writer, _pool(isolated_schema) as observer:
        async with pool.acquire() as holder:
            pid = await writer.fetchval("SELECT pg_backend_pid()")
            holder_pid = await holder.fetchval("SELECT pg_backend_pid()")
            assert len({holder_pid, pid, await observer.fetchval("SELECT pg_backend_pid()")}) == 3

            def capped(db):
                return SemanticCache(db, embedder, .9, expected_dim=DIM, cache_version="1",
                                     max_entries_per_namespace=1)

            original = await capped(writer).store(K1, SCOPE, Q, RESPONSE)
            async with asyncio.timeout(10), asyncio.TaskGroup() as group:
                async with holder.transaction():
                    await holder.execute("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))",
                                         "semantic_cache:" + K1)
                    pending = group.create_task(capped(writer).store(K1, SCOPE, Q, {"updated": True}))
                    # Match the actual lock tag, not merely a delayed task or an unrelated blocker.
                    while not await observer.fetchval("""
                        SELECT EXISTS (
                          SELECT FROM pg_locks w JOIN pg_locks h
                          USING (locktype, database, classid, objid, objsubid)
                          WHERE w.locktype = 'advisory' AND NOT w.granted AND h.granted
                            AND w.pid = $1 AND h.pid = $2 AND h.pid = ANY(pg_blocking_pids(w.pid))
                        )
                    """, pid, holder_pid):
                        assert not pending.done()
                    if other_namespace:
                        await capped(observer).store(K2, SCOPE, Q, RESPONSE)
                        assert (await capped(observer).lookup(K2, SCOPE, Q)).hit.response == RESPONSE
                    assert not pending.done()
                assert not holder.is_in_transaction()
                assert await pending == original
            assert not await observer.fetchval("""
                SELECT EXISTS (SELECT FROM pg_locks WHERE locktype = 'advisory'
                               AND pid IN ($1, $2))
            """, holder_pid, pid)
        stored = await rows(observer)
        assert [r["namespace"] for r in stored].count(K1) == 1
        assert json.loads(stored[0]["response"]) == {"updated": True}
        await capped(writer).store(K1, SCOPE, "How do I bake bread?", RESPONSE)
        assert sorted(r["namespace"] for r in await rows(observer)) == sorted([K1, K2] if other_namespace else [K1])


@pytest.mark.parametrize("case", [
    "fresh", "repeat", "dimension", "missing", "response", "index", "duplicates",
    "nullable", "primary_key", "default", "required_extra", "safe_extras",
])
async def test_migration_compatibility(empty_schema, case):
    sql = migration_body((Path(__file__).resolve().parents[1] / "db/migrations/003_semantic_cache.sql").read_text())
    table = sql.split("DO $check$")[0]
    variants = {
        "dimension": ("vector(384)", "vector(4)", "column: embedding"),
        "missing": ("last_hit_at", "different_name", "column: last_hit_at"),
        "response": ("JSONB", "TEXT", "column: response"),
        "nullable": ("JSONB          NOT NULL", "JSONB", "column: response"),
        "primary_key": ("BIGSERIAL PRIMARY KEY", "BIGSERIAL", "primary key"),
        "default": ("DEFAULT 0", "DEFAULT 1", "default: hit_count"),
    }
    async with _pool(empty_schema) as db, db.acquire() as conn, conn.transaction():
        schema = empty_schema["server_settings"]["search_path"].split(",")[0]
        assert await conn.fetchval("SELECT current_schema()") == schema
        if case in {"fresh", "repeat"}:
            await conn.execute(sql)
            if case == "repeat":
                await conn.execute(sql)
            assert await conn.fetchval("""
                SELECT atttypmod FROM pg_attribute WHERE attrelid = 'semantic_cache'::regclass
                AND attname = 'embedding'
            """) == 384
            return

        if case in {"required_extra", "safe_extras"}:
            await conn.execute(table)
            if case == "safe_extras":
                await conn.execute("ALTER TABLE semantic_cache ADD optional_text TEXT, "
                                   "ADD supplied TEXT NOT NULL DEFAULT 'ok'")
                await conn.execute(sql)
                return
            await conn.execute("ALTER TABLE semantic_cache ADD required_text TEXT NOT NULL")
            message = "Unexpected required"
        elif case in variants:
            before, after, message = variants[case]
            assert before in table
            await conn.execute(table.replace(before, after))
        else:
            await conn.execute(table)
            if case == "index":
                await conn.execute("CREATE INDEX idx_semantic_cache_identity ON semantic_cache (namespace)")
                message = "identity index"
            else:
                assert await conn.fetchval("SELECT to_regclass($1) IS NOT NULL", schema + ".semantic_cache")
                await conn.execute("""
                    INSERT INTO semantic_cache(namespace, scope, prompt_hash, embedding, response, expires_at)
                    SELECT $1, $2, $3, $4::vector, '{}'::jsonb, now() FROM generate_series(1, 2)
                """, K1, SCOPE.digest, prompt_hash(Q), vector_literal(np.ones(384), 384))
                with pytest.raises(asyncpg.UniqueViolationError):
                    async with conn.transaction():
                        await conn.execute(sql)
                assert await conn.fetchval("SELECT count(*) FROM semantic_cache") == 2
                return
        with pytest.raises(asyncpg.RaiseError, match=message):
            async with conn.transaction():
                await conn.execute(sql)


async def test_storage_scope_binds_model_and_identity_revision(monkeypatch):
    async def storage_key(name, forged=None):
        model = StubEmbedder({"hello": np.ones(384, dtype=np.float32)})
        model.name, model.dim = name, 384
        db = AsyncMock()
        db.fetchval.return_value, db.fetch.return_value = 384, []
        cache = SemanticCache(db, model, .9, expected_dim=384, cache_version="1")
        scope = cache.make_scope("generation")
        if forged:
            scope = replace(scope, digest=forged)
        await cache.lookup(K1, scope, "hello")
        return scope.digest, db.fetch.await_args.args[3]

    digest, key = await storage_key("model-a")
    assert (digest, key) == await storage_key("model-a")
    assert key != digest
    assert key != (await storage_key("model-b", digest))[1]
    assert key != (await storage_key("model-b", key))[1]
    monkeypatch.setattr("app.semantic_cache.IDENTITY_SCHEMA", "normalized-v0")
    assert key != (await storage_key("model-a", digest))[1]


async def test_store_schema_ambiguity_is_a_read_failure(embedder, caplog):
    db, cache = fake_cache(embedder)
    db.fetchval.side_effect = asyncpg.TransactionResolutionUnknownError()
    with pytest.raises(asyncpg.TransactionResolutionUnknownError):
        await cache.store(K1, SCOPE, Q, RESPONSE)
    db.fetchval.assert_awaited_once()
    db.acquire.assert_not_called()
    assert "write unconfirmed" not in caplog.text


@pytest.mark.parametrize("runner, hit", [
    (math.nextafter(.899999, 1), False),
    (.899999, False),
    (math.nextafter(.899999, 0), True),
])
async def test_decimal_gap_boundary(embedder, runner, hit):
    _, cache = fake_cache(embedder, rows=[candidate(.9), candidate(runner)])
    assert ((await cache.lookup(K1, SCOPE, Q)).hit is not None) == hit


@pytest.mark.parametrize("precision", [4, 28, 50])
async def test_gap_independent_of_decimal_context(embedder, precision):
    with localcontext() as ctx:
        ctx.prec = precision
        for runner, expected in [
            (math.nextafter(.899999, 1), LookupOutcome.MISS),
            (.899999, LookupOutcome.MISS),
            (math.nextafter(.899999, 0), LookupOutcome.HIT),
        ]:
            _, cache = fake_cache(embedder, rows=[candidate(.9), candidate(runner)])
            assert (await cache.lookup(K1, SCOPE, Q)).outcome == expected
            assert getcontext().prec == precision


@bounded_concurrency
async def test_cancelled_writer_releases_transaction(pool, isolated_schema, embedder):
    async with _pool(isolated_schema) as writer, pool.acquire() as holder:
        pid = await writer.fetchval("SELECT pg_backend_pid()")
        async with asyncio.TaskGroup() as group, holder.transaction():
            tag = "semantic_cache:" + K1
            await holder.execute("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", tag)
            cache = SemanticCache(writer, embedder, .9, expected_dim=DIM, cache_version="1")
            task = group.create_task(cache.store(K1, SCOPE, Q, RESPONSE))
            while not await holder.fetchval("SELECT pg_backend_pid() = ANY(pg_blocking_pids($1))", pid):
                assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not await holder.fetchval("SELECT EXISTS (SELECT FROM pg_locks WHERE pid=$1 "
                                            "AND locktype='advisory')", pid)
        assert not holder.is_in_transaction()
        async with writer.acquire() as conn:
            assert not conn.is_in_transaction()
            assert await conn.fetchval("SELECT pg_try_advisory_xact_lock(hashtextextended($1::text, 0))", tag)
            assert await conn.fetchval("SELECT count(*) FROM semantic_cache") == 0


@bounded_concurrency
async def test_cancel_after_upsert_rolls_back(pool, isolated_schema, embedder):
    inserted = asyncio.Event()
    resume = asyncio.Event()
    tag = "semantic_cache:" + K1
    try_lock = "SELECT pg_try_advisory_xact_lock(hashtextextended($1::text, 0))"
    count = "SELECT count(*) FROM semantic_cache WHERE namespace = $1"

    class PausedPool:
        fetchval = pool.fetchval  # Schema validation uses the actual pool.

        @asynccontextmanager
        async def acquire(self):
            async with pool.acquire() as conn:
                async def fetchval(sql, *args):
                    entry_id = await conn.fetchval(sql, *args)
                    # Pause only after INSERT RETURNING, before control returns to eviction.
                    assert conn.is_in_transaction()
                    assert await conn.fetchval(
                        "SELECT EXISTS (SELECT FROM semantic_cache WHERE id=$1 AND namespace=$2)",
                        entry_id, K1)
                    inserted.set()
                    await resume.wait()
                    return entry_id

                try:
                    yield SimpleNamespace(transaction=conn.transaction, execute=conn.execute,
                                          fetchval=fetchval)
                finally:
                    # Check before pool reset can conceal a leaked transaction.
                    assert not conn.is_in_transaction()

    async with _pool(isolated_schema) as other:
        pid = await pool.fetchval("SELECT pg_backend_pid()")
        assert pid != await other.fetchval("SELECT pg_backend_pid()")
        cache = SemanticCache(PausedPool(), embedder, .9, expected_dim=DIM, cache_version="1")
        async with asyncio.TaskGroup() as group:
            task = group.create_task(cache.store(K1, SCOPE, Q, RESPONSE))
            try:
                async with asyncio.timeout(10):
                    await inserted.wait()
                    assert not await other.fetchval(try_lock, tag)
                    assert await other.fetchval(count, K1) == 0
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
            finally:
                if not task.done():
                    task.cancel()
                resume.set()

        async with pool.acquire() as conn:
            assert conn.get_server_pid() == pid
            assert not conn.is_in_transaction()
            assert await conn.fetchval(count, K1) == 0
        assert await other.fetchval(count, K1) == 0
        assert await other.fetchval(try_lock, tag)
        successor = SemanticCache(other, embedder, .9, expected_dim=DIM, cache_version="1")
        assert await successor.store(K1, SCOPE, Q, RESPONSE) is not None
        assert await pool.fetchval(count, K1) == 1


@pytest.mark.asyncio
async def test_gateway_pointer_adapter_against_pgvector(pool, embedder):
    from app.cache_rules import CacheRules
    from app.semantic_backend import build_test_semantic_backend
    from tests.test_cache import make_cache, req, resp

    hook = await build_test_semantic_backend(
        pool, embedder, revision="pointer-test-v1", threshold=0.90, timeout=2,
    )
    exact = make_cache()
    rules = CacheRules()
    first_req = req(Q, temperature=0)
    first = await exact.lookup(first_req, K1, rules)
    prepared = await hook.lookup(exact, first_req, K1, rules, first)
    assert prepared.status == "MISS"
    assert await exact.store(
        first.key, resp("Paris"), "gemini", "m", "provider", ttl=60,
        semantic_context=prepared.context,
    )
    await hook.index(prepared, first.key, 60)

    async def query(text, key=K1, **kwargs):
        request = req(text, temperature=0, **kwargs)
        lookup = await exact.lookup(request, key, rules)
        return await hook.lookup(exact, request, key, rules, lookup)

    hit = await query("Which city is the capital of France?")
    assert hit.status == "HIT" and hit.entry.key == first.key
    assert hit.similarity == pytest.approx(0.95, abs=1e-5)
    assert (await query("What is the capital of Spain?")).status == "MISS"
    assert (await query("Which city is the capital of France?", K2)).status == "MISS"
    assert (await query("Which city is the capital of France?", max_tokens=12)).status == "MISS"

    raw = await pool.fetchrow("SELECT prompt_text, response FROM semantic_cache")
    assert raw["prompt_text"] is None
    payload = raw["response"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    assert payload["ref"] == first.key
    assert "Paris" not in json.dumps(payload)
    assert Q not in json.dumps(payload)

    # Purging gateway pointers cannot clear the offline storage prototype's other records.
    offline = SemanticCache(pool, embedder, threshold=0.90, expected_dim=DIM, cache_version="offline")
    await offline.store(K1, offline.make_scope("offline"), Q, RESPONSE)
    assert await hook.purge() == 1
    assert await pool.fetchval("SELECT count(*) FROM semantic_cache") == 1
    assert (await query("Which city is the capital of France?")).status == "MISS"
