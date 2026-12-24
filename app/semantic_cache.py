"""Experimental pgvector storage. No production lookup, eligibility or model selection."""
import asyncio
import hashlib
import json
import logging
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from uuid import UUID

import asyncpg
import numpy as np

log = logging.getLogger("gateway.semantic_cache")
DEFAULT_DIM = 384
MAX_DIM = 16_000
MAX_SECONDS = 365 * 86400
MAX_ENTRIES = 1_000_000
TOLERANCE = 1e-6
IDENTITY_SCHEMA = "original-utf8-v1"
NORMALIZATION = "ws-v1"
_COMPUTE = object()
_UNAVAILABLE = (
    TimeoutError, ConnectionError, asyncpg.ConnectionDoesNotExistError,
    asyncpg.ConnectionFailureError, asyncpg.ClientCannotConnectError,
    asyncpg.CannotConnectNowError, asyncpg.TooManyConnectionsError, asyncpg.AdminShutdownError,
)


class StorageUnavailable(Exception):
    """Transport or service outage inside the database boundary."""


@contextmanager
def _database(*, write=False):
    try:
        yield
    except asyncpg.TransactionResolutionUnknownError as exc:
        if not write:
            raise
        raise StorageUnavailable("write outcome unknown") from exc
    except _UNAVAILABLE as exc:
        raise StorageUnavailable(type(exc).__name__) from exc


def _count(value: int, name: str, limit: int = MAX_ENTRIES) -> int:
    if type(value) is not int or not 0 < value <= limit:
        raise ValueError(f"{name} must be an integer in [1, {limit}]")
    return value


def _positive(value: float, name: str) -> float:
    if type(value) not in (int, float) or not 0 < value <= MAX_SECONDS:
        raise ValueError(f"{name} must be in (0, {MAX_SECONDS}]")
    return float(value)


def schema_sql(dim: int = DEFAULT_DIM) -> str:
    _count(dim, "dimension", MAX_DIM)
    return f"""-- Offline prototype only. Requires pgvector. Apply explicitly in one transaction.
-- See docs/WEEK4_DAY2_SEMANTIC_CACHE.md for PowerShell and deployment safeguards.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_cache (
    id          BIGSERIAL PRIMARY KEY,
    namespace   TEXT           NOT NULL,   -- who may see this entry: authenticated API key UUID
    scope       TEXT           NOT NULL,   -- hash of model + system prompt + generation params
    embedding   vector({dim}) NOT NULL,
    prompt_hash TEXT           NOT NULL,
    prompt_text TEXT,                      -- NULL unless keep_prompt_text is on (prompts can be private)
    response    JSONB          NOT NULL,
    created_at  TIMESTAMPTZ    NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ    NOT NULL,
    hit_count   INTEGER        NOT NULL DEFAULT 0,
    last_hit_at TIMESTAMPTZ
);

DO $check$
DECLARE
    target regclass := 'semantic_cache'::regclass;
    col record;
    actual record;
BEGIN
    FOR col IN SELECT * FROM (VALUES
        ('id', 'int8', true),
        ('namespace', 'text', true),
        ('scope', 'text', true),
        ('embedding', 'vector', true),
        ('prompt_hash', 'text', true),
        ('prompt_text', 'text', false),
        ('response', 'jsonb', true),
        ('created_at', 'timestamptz', true),
        ('expires_at', 'timestamptz', true),
        ('hit_count', 'int4', true),
        ('last_hit_at', 'timestamptz', false)
    ) AS expected(name, typename, required)
    LOOP
        SELECT a.*, pg_get_expr(d.adbin, d.adrelid) AS default_expr INTO actual
        FROM pg_attribute a LEFT JOIN pg_attrdef d ON (d.adrelid, d.adnum) = (a.attrelid, a.attnum)
        WHERE a.attrelid = target AND a.attname = col.name AND NOT a.attisdropped;
        IF NOT FOUND OR actual.atttypid <> col.typename::regtype
           OR actual.attnotnull <> col.required OR actual.attgenerated <> ''
           OR actual.atttypmod <> (CASE WHEN col.name = 'embedding' THEN {dim} ELSE -1 END)
        THEN
            RAISE EXCEPTION 'Incompatible or missing semantic_cache column: %', col.name;
        END IF;
        IF (col.name = 'id' AND (
                pg_get_serial_sequence('semantic_cache', 'id') IS NULL
                OR actual.default_expr IS DISTINCT FROM format('nextval(%L::regclass)',
                    pg_get_serial_sequence('semantic_cache', 'id')::regclass::text)))
           OR (col.name = 'created_at' AND actual.default_expr IS DISTINCT FROM 'now()')
           OR (col.name = 'hit_count' AND actual.default_expr IS DISTINCT FROM '0')
           OR (col.name NOT IN ('id', 'created_at', 'hit_count') AND actual.default_expr IS NOT NULL)
        THEN
            RAISE EXCEPTION 'Incompatible semantic_cache default: %', col.name;
        END IF;
    END LOOP;
    IF EXISTS (
        SELECT FROM pg_attribute a
        LEFT JOIN pg_attrdef d ON (d.adrelid, d.adnum) = (a.attrelid, a.attnum)
        WHERE a.attrelid = target AND a.attnum > 0 AND NOT a.attisdropped
          AND a.attname NOT IN ('id', 'namespace', 'scope', 'embedding', 'prompt_hash',
                                'prompt_text', 'response', 'created_at', 'expires_at',
                                'hit_count', 'last_hit_at')
          AND a.attnotnull AND a.attidentity = '' AND a.attgenerated = ''
          AND (d.oid IS NULL OR pg_get_expr(d.adbin, d.adrelid) ~ '^NULL(::|$)')
    ) THEN
        RAISE EXCEPTION 'Unexpected required semantic_cache column without usable default';
    END IF;
    IF NOT EXISTS (
        SELECT FROM pg_constraint c JOIN pg_attribute a ON a.attrelid = c.conrelid
        WHERE c.conrelid = target AND c.contype = 'p' AND a.attname = 'id'
          AND c.conkey = ARRAY[a.attnum]
    ) THEN
        RAISE EXCEPTION 'Expected semantic_cache primary key on id';
    END IF;
END;
$check$;

CREATE UNIQUE INDEX IF NOT EXISTS idx_semantic_cache_identity
    ON semantic_cache (namespace, scope, prompt_hash);

DO $identity$
BEGIN
    IF NOT EXISTS (
        SELECT FROM pg_index i JOIN pg_class idx ON idx.oid = i.indexrelid
        JOIN pg_am am ON am.oid = idx.relam
        WHERE i.indrelid = 'semantic_cache'::regclass AND idx.relname = 'idx_semantic_cache_identity'
          AND am.amname = 'btree' AND i.indisunique AND i.indisvalid AND i.indisready
          AND i.indimmediate AND i.indpred IS NULL AND i.indexprs IS NULL
          AND i.indnatts = 3 AND i.indnkeyatts = 3
          AND pg_get_indexdef(i.indexrelid, 1, false) = 'namespace'
          AND pg_get_indexdef(i.indexrelid, 2, false) = 'scope'
          AND pg_get_indexdef(i.indexrelid, 3, false) = 'prompt_hash'
          AND i.indoption = '0 0 0'::int2vector
          AND NOT EXISTS (
              SELECT FROM unnest(i.indclass) AS op(oid)
              JOIN pg_opclass oc ON oc.oid = op.oid WHERE NOT oc.opcdefault
          )
    ) THEN
        RAISE EXCEPTION 'Incompatible semantic_cache identity index';
    END IF;
END;
$identity$;

-- Lookups always filter on namespace + scope first, which leaves few rows to compare, so an exact scan over those
-- rows is fast and loses no recall. See 003b_semantic_cache_hnsw.sql for when an approximate index becomes worth it.
CREATE INDEX IF NOT EXISTS idx_semantic_cache_lookup ON semantic_cache (namespace, scope, expires_at);
CREATE INDEX IF NOT EXISTS idx_semantic_cache_expiry ON semantic_cache (expires_at);
"""


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prompt_hash(prompt: str) -> str:
    """Exact identity is the original UTF-8 text, including all whitespace."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheScope:
    digest: str
    embedding_model: str
    cache_version: str
    normalization_version: str


def make_scope(model: str, system_prompt: str | None = None, params: dict | None = None, *,
               embedding_model: str, cache_version: str, normalization_version: str = NORMALIZATION) -> CacheScope:
    """Callers must supply all response-affecting parameters and bump versions on changes."""
    for field in (model, embedding_model, cache_version, normalization_version):
        if not isinstance(field, str) or not field.strip():
            raise ValueError("Scope identifiers cannot be blank")
    if system_prompt is not None and not isinstance(system_prompt, str):
        raise ValueError("Expected a text system prompt")
    if params is not None and not isinstance(params, dict):
        raise ValueError("Expected a generation parameter mapping")
    canonical = json.dumps({"model": model, "system": system_prompt or "", "params": params or {},
                            "embedding_model": embedding_model, "cache_version": cache_version,
                            "normalization": normalization_version},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return CacheScope(hashlib.sha256(canonical.encode()).hexdigest(), embedding_model,
                      cache_version, normalization_version)


def _identity(namespace: str, scope: str) -> str:
    if not isinstance(namespace, str) or not re.fullmatch(r"[0-9a-f]{64}", scope):
        raise ValueError("Expected API key UUID and scope digest")
    try:
        return str(UUID(namespace))
    except ValueError:
        raise ValueError("Expected API key UUID") from None


def _vector(value, dim: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (dim,) or array.dtype.kind not in "iuf":
        raise ValueError("Expected one numeric vector of the configured dimension")
    if not np.isfinite(array).all() or not array.any():
        raise ValueError("Cosine vectors must be finite and nonzero")
    # A positive common scale preserves cosine. Keep float32 squared norms
    # normal and leave headroom for summing up to MAX_DIM components.
    array = array.astype(np.float64, copy=False)
    peak = np.max(np.abs(array))
    limits = np.finfo(np.float32)
    if peak < math.sqrt(limits.tiny) or peak > math.sqrt(float(limits.max) / (2 * dim)):
        with np.errstate(under="ignore"):
            array = array / peak
    with np.errstate(over="ignore", under="ignore"):
        array = array.astype(np.float32, copy=False)
    if not np.isfinite(array).all() or not array.any():
        raise ValueError("Cosine vectors must be finite and nonzero")
    return array


def vector_literal(vector, dim: int) -> str:
    _count(dim, "dimension", MAX_DIM)
    return "[" + ",".join(f"{float(x):.9g}" for x in _vector(vector, dim)) + "]"


@dataclass(frozen=True)
class CacheHit:
    id: int
    response: dict
    score: float
    age_s: float


class LookupOutcome(str, Enum):
    HIT = "hit"
    MISS = "miss"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CacheLookup:
    hit: CacheHit | None
    embedding: np.ndarray | None       # reuse it for store() so the prompt is embedded only once
    best_score: float | None           # similarity of the closest entry even if below the threshold (for metrics)


    @property
    def outcome(self) -> LookupOutcome:
        if self.hit is not None:
            return LookupOutcome.HIT
        return LookupOutcome.MISS if self.embedding is not None else LookupOutcome.UNAVAILABLE


def _score(value) -> float:
    score = float(value)
    if not math.isfinite(score) or not -1 - TOLERANCE <= score <= 1 + TOLERANCE:
        raise ValueError("Invalid cosine similarity")
    return min(1.0, max(-1.0, score))


class SemanticCache:
    def __init__(self, pool, embedder, threshold: float, *, expected_dim: int, cache_version: str,
                 ttl_s: float = 3600, keep_prompt_text: bool = False,
                 max_entries_per_namespace: int = 10_000):
        self._dim = _count(expected_dim, "dimension", MAX_DIM)
        if embedder.dim != self._dim:
            raise ValueError("Embedder and storage dimensions differ")
        if not isinstance(cache_version, str) or not cache_version.strip():
            raise ValueError("Expected an explicit embedding revision")
        self._model = embedder.name
        if not isinstance(self._model, str) or not self._model.strip():
            raise ValueError("Expected an embedding model name")
        self._identity_schema = IDENTITY_SCHEMA
        self._version = cache_version
        self.threshold = _positive(threshold, "threshold")
        if self.threshold > 1:
            raise ValueError("threshold must be in (0, 1]")
        self.ttl_s = _positive(ttl_s, "ttl_s")
        self._max_entries = _count(max_entries_per_namespace, "namespace capacity")
        if type(keep_prompt_text) is not bool:
            raise ValueError("keep_prompt_text requires a boolean")
        self._keep_text = keep_prompt_text
        self._pool, self._embedder = pool, embedder
        self._schema_checked = False

    def make_scope(self, model, system_prompt=None, params=None) -> CacheScope:
        return make_scope(model, system_prompt, params, embedding_model=self._model,
                          cache_version=self._version)

    def _key(self, namespace, scope):
        if (not isinstance(scope, CacheScope) or scope.embedding_model != self._model
                or self._embedder.name != self._model or not isinstance(scope.digest, str)
                or scope.cache_version != self._version or scope.normalization_version != NORMALIZATION):
            raise ValueError("Incompatible embedding scope")
        namespace = _identity(namespace, scope.digest)
        # Caller metadata is never sufficient to select a storage partition.
        material = json.dumps([scope.digest, self._model, self._dim, self._version,
                               NORMALIZATION, self._identity_schema], separators=(",", ":"))
        return namespace, hashlib.sha256(material.encode()).hexdigest()

    async def validate_schema(self) -> None:
        """Check once when attaching a pool, without executing DDL."""
        dim = await self._pool.fetchval("""
            SELECT atttypmod FROM pg_attribute
            WHERE attrelid = 'semantic_cache'::regclass AND attname = 'embedding'
              AND atttypid = 'vector'::regtype AND NOT attisdropped
        """)
        if dim != self._dim:
            raise ValueError("Database vector dimension mismatch")
        self._schema_checked = True

    async def _embed(self, prompt: str) -> np.ndarray:
        batch = np.asarray(await self._embedder.embed([normalize_prompt(prompt)]))
        if batch.shape != (1, self._dim):
            raise ValueError("Expected a single embedding of the configured dimension")
        return _vector(batch[0], self._dim)

    async def lookup(self, namespace: str, scope: CacheScope, prompt: str, *,
                     timeout_s: float | None = None) -> CacheLookup:
        namespace, digest = self._key(namespace, scope)
        identity = prompt_hash(prompt)
        selected = None
        deadline = asyncio.timeout(timeout_s)
        try:
            async with deadline:
                embedding = await self._embed(prompt)
                with _database():
                    if not self._schema_checked:
                        await self.validate_schema()
                    rows = await self._pool.fetch("""
                        SELECT id, response, created_at, prompt_hash = $4 AS exact,
                               1 - (embedding <=> $1::vector) AS score,
                               EXTRACT(EPOCH FROM (now() - created_at)) AS age_s
                        FROM semantic_cache
                        WHERE namespace = $2 AND scope = $3 AND expires_at > now()
                        ORDER BY (prompt_hash = $4) DESC, embedding <=> $1::vector, id
                        LIMIT 2
                    """, vector_literal(embedding, self._dim), namespace, digest, identity)
                if not rows:
                    return CacheLookup(None, embedding, None)
                row = rows[0]
                score = _score(row["score"])
                if not row["exact"]:
                    # Exact arithmetic on round-trip decimal strings, independent of Decimal context.
                    tied = (len(rows) > 1 and
                            abs(Fraction(str(score)) - Fraction(str(_score(rows[1]["score"]))))
                            <= Fraction(str(TOLERANCE)))
                    if tied or score < self.threshold:
                        return CacheLookup(None, embedding, score)
                response = row["response"]
                if isinstance(response, str):
                    response = json.loads(response)
                if not isinstance(response, dict):
                    raise ValueError("Cached response must be an object")
                hit = CacheHit(row["id"], response, score, float(row["age_s"]))
                selected = CacheLookup(hit, embedding, score)
                # Best-effort refresh guard. Write timestamps can collide.
                try:
                    with _database():
                        await self._pool.execute("""
                            UPDATE semantic_cache SET hit_count = hit_count + 1, last_hit_at = now()
                            WHERE id = $1 AND created_at = $2 AND namespace = $3 AND scope = $4
                              AND expires_at > now() AND response = $5::jsonb
                        """, row["id"], row["created_at"], namespace, digest,
                             row["response"] if isinstance(row["response"], str) else json.dumps(response))
                except (StorageUnavailable, asyncpg.TransactionResolutionUnknownError,
                        asyncpg.NumericValueOutOfRangeError):
                    log.warning("Cache hit statistics unconfirmed")
                return selected
        except TimeoutError:
            if not deadline.expired():
                raise
            if selected is not None:
                log.warning("Cache hit statistics timed out")
                return selected
            raise StorageUnavailable("lookup deadline") from None

    async def store(self, namespace: str, scope: CacheScope, prompt: str, response: dict,
                    embedding=_COMPUTE, ttl_s: float | None = None) -> int | None:
        namespace, digest = self._key(namespace, scope)
        ttl = self.ttl_s if ttl_s is None else _positive(ttl_s, "ttl_s")
        if embedding is None:  # Explicitly forwarded from an unavailable lookup.
            return None
        if not isinstance(response, dict):
            raise ValueError("Response must be an object")
        vec = vector_literal(await self._embed(prompt) if embedding is _COMPUTE else embedding, self._dim)
        payload = json.dumps(response, allow_nan=False)
        identity = prompt_hash(prompt)
        if not self._schema_checked:
            with _database():
                await self.validate_schema()
        with _database(write=True):
            return await self._write(namespace, digest, identity, prompt, vec, payload, ttl)

    async def _write(self, namespace, scope, identity, prompt, vec, payload, ttl):
        async with self._pool.acquire() as conn, conn.transaction(isolation="read_committed"):
            # Separate statement so a waiting writer sees the previous commit in its next snapshot.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))",
                               "semantic_cache:" + namespace)
            entry_id = await conn.fetchval("""
                INSERT INTO semantic_cache
                    (namespace, scope, embedding, prompt_hash, prompt_text, response, created_at, expires_at)
                VALUES ($1, $2, $3::vector, $4, $5, $6::jsonb, statement_timestamp(),
                        statement_timestamp() + make_interval(secs => $7))
                ON CONFLICT (namespace, scope, prompt_hash) DO UPDATE SET
                    embedding = excluded.embedding, prompt_text = excluded.prompt_text,
                    response = excluded.response, created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                RETURNING id
            """, namespace, scope, vec, identity, prompt if self._keep_text else None, payload, ttl)
            await conn.execute("""
                DELETE FROM semantic_cache WHERE namespace = $1 AND (
                    expires_at <= statement_timestamp() OR id IN (
                        SELECT id FROM semantic_cache
                        WHERE namespace = $1 AND expires_at > statement_timestamp()
                        ORDER BY created_at DESC, id DESC OFFSET $2
                    )
                )
            """, namespace, self._max_entries)
        return entry_id

    async def purge_expired(self, batch: int = 1000) -> int:
        _count(batch, "batch")
        with _database(write=True):
            result = await self._pool.execute(
                "DELETE FROM semantic_cache WHERE id IN (SELECT id FROM semantic_cache "
                "WHERE expires_at <= now() ORDER BY expires_at, id LIMIT $1 FOR UPDATE SKIP LOCKED)",
                batch)
        return int(result.split()[-1])


class FailOpenSemanticCache:
    """Infrastructure failures become misses. The lookup deadline is cooperative."""

    def __init__(self, inner, lookup_timeout_s: float = 0.25):
        self._inner = inner
        self._timeout = _positive(lookup_timeout_s, "lookup_timeout_s")

    @property
    def threshold(self):
        return self._inner.threshold

    def make_scope(self, model, system_prompt=None, params=None) -> CacheScope:
        return self._inner.make_scope(model, system_prompt, params)

    async def lookup(self, namespace: str, scope: CacheScope, prompt: str) -> CacheLookup:
        try:
            return await self._inner.lookup(namespace, scope, prompt, timeout_s=self._timeout)
        except StorageUnavailable:
            log.warning("Semantic cache lookup unavailable")
            return CacheLookup(None, None, None)

    async def store(self, namespace: str, scope: CacheScope, prompt: str, response: dict,
                    embedding=_COMPUTE, ttl_s: float | None = None) -> int | None:
        try:
            return await self._inner.store(namespace, scope, prompt, response, embedding, ttl_s)
        except StorageUnavailable:
            log.warning("Semantic cache write unconfirmed; no retry")
            return None

    async def purge_expired(self, batch: int = 1000) -> int:
        try:
            return await self._inner.purge_expired(batch)
        except StorageUnavailable:
            log.warning("Semantic cache purge unconfirmed; no retry")
            return 0
