# Week 4 Day 2 — experimental pgvector storage

**Semantic cache lookup and reuse remain disabled in the production gateway.**
Day 1 found no model meeting 98% precision with positive recall. This prototype
selects no production model or threshold, initializes no model at startup and
does not change Redis, provider routing or the gateway request path.

## Identity and selection

- Supply a borrowed asyncpg pool, an async embedder, an explicit dimension
  (1 to 16,000), a nonempty compatibility revision (`cache_version`), and a
  threshold in (0, 1]. Migration 003 uses 384 dimensions. The first valid
  lookup or store checks the database dimension. Recreate the cache after DDL.
- Use the authenticated API-key UUID as namespace. UUID syntax does not
  establish ownership. Never accept a namespace or scope from a client.
- Use `cache.make_scope(model, system_prompt, params)`. The deterministic
  scope digest is an input, never the SQL key. The cache hashes it together
  with its own embedder name, dimension, compatibility revision, ws-v1
  normalization and original-utf8-v1 prompt identity revision. Lookup and store reject foreign
  embedding metadata. Callers still own request eligibility, resolved routing,
  all response-affecting parameters, accurate embedder names, and revision bumps
  for model or preprocessing changes. Vectors cannot prove their own provenance.
  Changing the identity scheme requires a new identity revision. The new
  storage scope invalidates normalized-identity entries without deleting or
  migrating them. Never fall back to reading legacy keys.
- Exact identity is SHA-256 over the original UTF-8 prompt. Indentation,
  newlines, and spaces inside quotes are significant. Only embedding input
  uses ws-v1 (collapse whitespace and trim). Different exact identities can
  still have identical vectors. Semantic matching alone is unsafe for code.
- Lookup considers only live rows in the same namespace and scope. Exact
  identity wins even below threshold. Otherwise the best cosine score must
  meet the threshold and beat the runner-up by more than 0.000001. A tie
  within this absolute tolerance is a miss, even across the threshold.
  Compare the shortest round-trip decimal representations of the scores
  as exact fractions. The inclusive gap of 0.000001 is independent of the
  caller's decimal precision.
  Scores outside [-1, 1] by more than that tolerance are invalid. Smaller
  numerical overshoots are clamped. A miss can still report the nearest score.
- Only the same namespace, scope and exact hash refresh a row. A refresh
  updates vector, response, TTL and retention choice. Raw original text is
  stored only with `keep_prompt_text=True`. A refresh without opt-in clears
  it. Hashes do not guarantee anonymity. Responses and vectors may also
  contain sensitive data. Use synthetic inputs only.

## Lookup outcomes and failure policy

- `LookupOutcome.HIT` returns the selected snapshot. A later eviction or
  refresh does not revoke it. Best-effort hit accounting checks ID, write time,
  response equality, namespace, scope and freshness. Timestamps are not unique
  revisions. A same-time refresh with the same response can still receive
  a stale hit. Zero rows updated is harmless. Transport
  failure, ambiguous update, counter overflow or deadline during statistics
  preserves the hit. Unexpected programming, schema and protocol errors propagate.
- `LookupOutcome.MISS` is a healthy miss. Pass the exact same prompt,
  namespace and scope, plus `embedding=result.embedding`, to an awaited
  store. An ambiguous semantic miss may still be stored by exact identity.
- `LookupOutcome.UNAVAILABLE` has no reusable embedding. Skip storage.
  Explicitly forwarding `embedding=None` also skips the write without embedding.
  Omitting the argument entirely requests standalone embedding and storage.
- The fail-open wrapper recognizes built-in TimeoutError and ConnectionError
  inside database calls and asyncpg ConnectionDoesNotExistError,
  ConnectionFailureError, ClientCannotConnectError, CannotConnectNowError,
  TooManyConnectionsError and AdminShutdownError. The broad asyncpg
  PostgresConnectionError parent, protocol violations and rejections are
  not on the allowlist. TransactionResolutionUnknownError on writes is
  unconfirmed and logged without retry. On reads it propagates. Store
  failures return None and purge failures return zero with a warning.
- The cooperative 250 ms lookup deadline includes embedding and statistics.
  Cancellation cleanup or thread inference may outlast it. Embedding exceptions
  and external cancellation propagate. Store and purge have no wrapper deadline.
  There are no detached writes.
- Transaction-scoped advisory locks serialize cooperating writers by namespace.
  Live capacity is 1 to 1,000,000 rows per namespace across scopes. Expired
  rows do not count. Eviction keeps the newest writes by timestamp then ID.
  TTL must be positive and at most 365 days. Purge batches are 1 to 1,000,000.

## Validation

Use the repository development dependencies. With the dedicated URL unset,
database cases skip. No application database URL is used by these fixtures.

~~~powershell
python -m pytest -q -rs tests/test_semantic_cache.py
~~~

### Future disposable database validation only, after separate approval

Use only the standalone Compose file and an unused loopback port 55482.
Supply a fresh test-only password in the process environment via a credential
manager. Never reuse an application password or point at an existing database.
The isolated project owns its own volume. The existing gateway Compose file,
PostgreSQL service, initialization SQL and volumes are independent.

~~~powershell
$compose = 'docker-compose.pgvector-test.yml'
if (-not $env:SEMANTIC_CACHE_TEST_PASSWORD) { throw 'Missing disposable test password' }
docker compose -f $compose up -d --wait vector-test
if ($LASTEXITCODE) { throw 'Disposable service failed to start' }
Get-Content -Raw -Encoding UTF8 db/migrations/003_semantic_cache.sql |
    docker compose -f $compose exec -T vector-test sh -c 'psql -X -v ON_ERROR_STOP=1 -1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f -'
if ($LASTEXITCODE) { throw 'Migration failed' }
$encoded = [uri]::EscapeDataString($env:SEMANTIC_CACHE_TEST_PASSWORD)
$env:SEMANTIC_CACHE_TEST_DATABASE_URL = "postgresql://semantic_test:$encoded@127.0.0.1:55482/semantic_cache_disposable"
try {
    python -m pytest -q -rs tests/test_semantic_cache.py
} finally {
    Remove-Item Env:SEMANTIC_CACHE_TEST_DATABASE_URL
    Remove-Variable encoded
}
~~~

The migration requires extension privileges. Use a trusted search path and
one transaction. It checks column types, nullability, defaults, vector dimension,
the ID primary key and the unique identity index. Extra required columns
must supply a default, identity or generated value. Arbitrary default
expressions are not executed to prove they return non-null values. Incompatible objects and
duplicate identities must fail without automatic repair. The SQL file and
the generated default schema are compared in full.

Tests require pgvector already installed in public. The fixture accepts only the
dedicated loopback service and verifies the connected role and database. Each
test owns a fresh random schema. Pools close before schema cleanup. Migration
cases exercise the 384-dimensional DDL without extension installation.
Storage cases use four-dimensional fixtures. Lock tests inspect PostgreSQL
blocking relationships across independent connections. The PostgreSQL-only
cancellation cases cover both waiting for the lock and rolling back after
upsert, before eviction. Offline runs cannot verify those behaviors.
The dedicated volume
persists across runs. Verify its identity and disposability before use.
Do not apply 003b. Measure filtered recall and latency before considering HNSW.
