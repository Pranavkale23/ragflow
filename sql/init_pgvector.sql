-- PostgreSQL + pgvector Feature Store & Observability Schema

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id              BIGSERIAL PRIMARY KEY,
    source_type     TEXT NOT NULL,
    external_id     TEXT NOT NULL,
    title           TEXT NOT NULL,
    url             TEXT NOT NULL DEFAULT '',
    content_hash    TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 1,
    status          TEXT NOT NULL DEFAULT 'active', -- 'active' | 'deleted'
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_synced_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ NULL,
    CONSTRAINT uq_documents_source_external UNIQUE (source_type, external_id)
);

CREATE INDEX IF NOT EXISTS idx_documents_source_status
    ON documents (source_type, status);

CREATE TABLE IF NOT EXISTS document_chunks (
    id              BIGSERIAL PRIMARY KEY,
    document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    section_heading TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL DEFAULT 0,
    embedding       VECTOR(1536) NOT NULL,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_chunk_idx UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id
    ON document_chunks (document_id);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS sync_runs (
    run_id                TEXT PRIMARY KEY,
    source_type           TEXT NOT NULL,
    status                TEXT NOT NULL,
    docs_new              INTEGER NOT NULL DEFAULT 0,
    docs_updated          INTEGER NOT NULL DEFAULT 0,
    docs_unchanged        INTEGER NOT NULL DEFAULT 0,
    docs_deleted          INTEGER NOT NULL DEFAULT 0,
    chunks_written        INTEGER NOT NULL DEFAULT 0,
    chunks_removed        INTEGER NOT NULL DEFAULT 0,
    tokens_used           INTEGER NOT NULL DEFAULT 0,
    tokens_saved_estimate INTEGER NOT NULL DEFAULT 0,
    cost_usd              DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error_message         TEXT NULL,
    started_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at           TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS api_cost_logs (
    id                BIGSERIAL PRIMARY KEY,
    run_id            TEXT NOT NULL,
    operation_type    TEXT NOT NULL, -- 'embedding' | 'chat'
    model             TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    cost_usd          DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    metadata          JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_cost_logs_created_at
    ON api_cost_logs (created_at DESC);
