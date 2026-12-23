-- Offline prototype only. Requires pgvector. Apply explicitly in one transaction.
-- See docs/WEEK4_DAY2_SEMANTIC_CACHE.md for PowerShell and deployment safeguards.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS semantic_cache (
    id          BIGSERIAL PRIMARY KEY,
    namespace   TEXT           NOT NULL,   -- who may see this entry: authenticated API key UUID
    scope       TEXT           NOT NULL,   -- hash of model + system prompt + generation params
    embedding   vector(384) NOT NULL,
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
           OR actual.atttypmod <> (CASE WHEN col.name = 'embedding' THEN 384 ELSE -1 END)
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
