"""PostgreSQL + pgvector implementation of the AI Feature Store."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from src.pipeline.models import (
    CleanedDocument,
    CostRecord,
    DocumentStatus,
    EmbeddedChunk,
    SourceType,
    StoredDocument,
    SyncRunSummary,
)
from src.pipeline.storage.base import FeatureStoreBackend, RetrievedChunk


class PgVectorStore(FeatureStoreBackend):
    """Production vector store and observability registry backed by PostgreSQL + pgvector."""

    def __init__(self, database_url: str, schema_sql_path: Path | None = None) -> None:
        self.database_url = database_url
        self.schema_sql_path = schema_sql_path or (
            Path(__file__).resolve().parents[3] / "sql" / "init_pgvector.sql"
        )

    def _connect(self, with_vector: bool = True) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url, row_factory=dict_row)
        if with_vector:
            try:
                register_vector(conn)
            except psycopg.Error:
                # Extension might not exist yet prior to init_schema()
                conn.rollback()
        return conn

    def init_schema(self) -> None:
        ddl = self.schema_sql_path.read_text(encoding="utf-8")
        with self._connect(with_vector=False) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def list_documents(
        self,
        source_type: SourceType | None = None,
        include_deleted: bool = True,
    ) -> list[StoredDocument]:
        clauses: list[str] = []
        params: list[Any] = []
        if source_type is not None:
            clauses.append("source_type = %s")
            params.append(source_type.value)
        if not include_deleted:
            clauses.append("status = 'active'")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, source_type, external_id, title, url, content_hash,
                   version, status, metadata, updated_at, last_synced_at, deleted_at
            FROM documents
            {where_sql}
            ORDER BY last_synced_at DESC, id DESC
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        return [self._row_to_stored_doc(r) for r in rows]

    def upsert_document_with_chunks(
        self,
        doc: CleanedDocument,
        embedded_chunks: list[EmbeddedChunk],
        existing: StoredDocument | None = None,
    ) -> tuple[StoredDocument, int, int]:
        now = datetime.now(timezone.utc)
        next_version = (existing.version + 1) if existing is not None else 1

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (
                        source_type, external_id, title, url, content_hash,
                        version, status, metadata, updated_at, last_synced_at, deleted_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, 'active', %s::jsonb, %s, %s, NULL)
                    ON CONFLICT (source_type, external_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        url = EXCLUDED.url,
                        content_hash = EXCLUDED.content_hash,
                        version = documents.version + 1,
                        status = 'active',
                        metadata = EXCLUDED.metadata,
                        updated_at = EXCLUDED.updated_at,
                        last_synced_at = EXCLUDED.last_synced_at,
                        deleted_at = NULL
                    RETURNING id, source_type, external_id, title, url, content_hash,
                              version, status, metadata, updated_at, last_synced_at, deleted_at
                    """,
                    (
                        doc.source_type.value,
                        doc.external_id,
                        doc.title,
                        doc.url,
                        doc.content_hash,
                        next_version,
                        json.dumps(doc.metadata),
                        doc.updated_at,
                        now,
                    ),
                )
                doc_row = cur.fetchone()
                doc_id = int(doc_row["id"])

                # Remove any stale chunks before inserting the updated chunk set
                cur.execute(
                    "DELETE FROM document_chunks WHERE document_id = %s",
                    (doc_id,),
                )
                chunks_removed = cur.rowcount or 0

                for item in embedded_chunks:
                    cur.execute(
                        """
                        INSERT INTO document_chunks (
                            document_id, chunk_index, section_heading, content,
                            token_count, embedding, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                        """,
                        (
                            doc_id,
                            item.chunk.chunk_index,
                            item.chunk.section_heading,
                            item.chunk.content,
                            item.chunk.token_count,
                            item.embedding,
                            json.dumps(item.chunk.metadata),
                        ),
                    )
            conn.commit()

        return self._row_to_stored_doc(doc_row), len(embedded_chunks), chunks_removed

    def mark_documents_deleted(self, docs: list[StoredDocument]) -> int:
        if not docs:
            return 0
        doc_ids = [d.id for d in docs]
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM document_chunks WHERE document_id = ANY(%s)",
                    (doc_ids,),
                )
                chunks_removed = cur.rowcount or 0
                cur.execute(
                    """
                    UPDATE documents
                    SET status = 'deleted', deleted_at = %s, last_synced_at = %s
                    WHERE id = ANY(%s)
                    """,
                    (now, now, doc_ids),
                )
            conn.commit()
        return chunks_removed

    def count_tokens_for_documents(self, doc_ids: list[int]) -> int:
        if not doc_ids:
            return 0
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COALESCE(SUM(token_count), 0) AS total FROM document_chunks WHERE document_id = ANY(%s)",
                    (doc_ids,),
                )
                row = cur.fetchone()
        return int(row["total"] if row else 0)

    def search_similar_chunks(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_type: SourceType | None = None,
    ) -> list[RetrievedChunk]:
        source_filter = "AND d.source_type = %s" if source_type is not None else ""
        params: list[Any] = [query_embedding]
        if source_type is not None:
            params.append(source_type.value)
        params.extend([query_embedding, top_k])

        sql = f"""
            SELECT
                c.id AS chunk_id,
                d.id AS document_id,
                d.source_type,
                d.external_id,
                d.title,
                d.url,
                d.version,
                c.section_heading,
                c.content,
                c.token_count,
                c.metadata,
                1 - (c.embedding <=> %s::vector) AS similarity
            FROM document_chunks c
            INNER JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'active'
            {source_filter}
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                document_id=int(r["document_id"]),
                source_type=SourceType(r["source_type"]),
                external_id=r["external_id"],
                title=r["title"],
                url=r["url"],
                version=int(r["version"]),
                section_heading=r["section_heading"],
                content=r["content"],
                token_count=int(r["token_count"]),
                similarity=round(float(r["similarity"]), 6),
                metadata=r["metadata"] or {},
            )
            for r in rows
        ]

    def record_sync_run(self, summary: SyncRunSummary) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO sync_runs (
                        run_id, source_type, status, docs_new, docs_updated,
                        docs_unchanged, docs_deleted, chunks_written, chunks_removed,
                        tokens_used, tokens_saved_estimate, cost_usd, error_message,
                        started_at, finished_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (run_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        docs_new = EXCLUDED.docs_new,
                        docs_updated = EXCLUDED.docs_updated,
                        docs_unchanged = EXCLUDED.docs_unchanged,
                        docs_deleted = EXCLUDED.docs_deleted,
                        chunks_written = EXCLUDED.chunks_written,
                        chunks_removed = EXCLUDED.chunks_removed,
                        tokens_used = EXCLUDED.tokens_used,
                        tokens_saved_estimate = EXCLUDED.tokens_saved_estimate,
                        cost_usd = EXCLUDED.cost_usd,
                        error_message = EXCLUDED.error_message,
                        finished_at = EXCLUDED.finished_at
                    """,
                    (
                        summary.run_id,
                        summary.source_type,
                        summary.status,
                        summary.docs_new,
                        summary.docs_updated,
                        summary.docs_unchanged,
                        summary.docs_deleted,
                        summary.chunks_written,
                        summary.chunks_removed,
                        summary.tokens_used,
                        summary.tokens_saved_estimate,
                        summary.cost_usd,
                        summary.error_message,
                        summary.started_at,
                        summary.finished_at,
                    ),
                )
            conn.commit()

    def get_sync_runs(self, limit: int = 50) -> list[SyncRunSummary]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id, source_type, status, docs_new, docs_updated,
                           docs_unchanged, docs_deleted, chunks_written, chunks_removed,
                           tokens_used, tokens_saved_estimate, cost_usd, error_message,
                           started_at, finished_at
                    FROM sync_runs
                    ORDER BY started_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
        return [SyncRunSummary(**r) for r in rows]

    def log_cost(self, record: CostRecord) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO api_cost_logs (
                        run_id, operation_type, model, prompt_tokens,
                        completion_tokens, total_tokens, cost_usd, metadata, created_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        record.run_id,
                        record.operation_type,
                        record.model,
                        record.prompt_tokens,
                        record.completion_tokens,
                        record.total_tokens,
                        record.cost_usd,
                        json.dumps(record.metadata),
                        record.created_at,
                    ),
                )
            conn.commit()

    def get_cost_logs(self, limit: int = 100) -> list[CostRecord]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT run_id, operation_type, model, prompt_tokens,
                           completion_tokens, total_tokens, cost_usd, metadata, created_at
                    FROM api_cost_logs
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
                rows = cur.fetchall()
        return [CostRecord(**r) for r in rows]

    def get_cost_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        COALESCE(SUM(total_tokens), 0) AS total_tokens,
                        COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                        COUNT(*) AS total_calls
                    FROM api_cost_logs
                    """
                )
                totals = dict(cur.fetchone() or {})
                cur.execute(
                    """
                    SELECT operation_type, model,
                           COALESCE(SUM(total_tokens), 0) AS tokens,
                           COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                           COUNT(*) AS calls
                    FROM api_cost_logs
                    GROUP BY operation_type, model
                    ORDER BY cost_usd DESC
                    """
                )
                breakdown = [dict(r) for r in cur.fetchall()]
                cur.execute(
                    "SELECT COALESCE(SUM(tokens_saved_estimate), 0) AS saved FROM sync_runs"
                )
                saved = int((cur.fetchone() or {}).get("saved", 0))
        return {
            "total_tokens": int(totals.get("total_tokens", 0)),
            "total_cost_usd": round(float(totals.get("total_cost_usd", 0.0)), 8),
            "total_calls": int(totals.get("total_calls", 0)),
            "tokens_saved_by_cdc": saved,
            "breakdown": breakdown,
        }

    @staticmethod
    def _row_to_stored_doc(row: dict[str, Any]) -> StoredDocument:
        return StoredDocument(
            id=int(row["id"]),
            source_type=SourceType(row["source_type"]),
            external_id=row["external_id"],
            title=row["title"],
            url=row["url"],
            content_hash=row["content_hash"],
            version=int(row["version"]),
            status=DocumentStatus(row["status"]),
            metadata=row["metadata"] or {},
            updated_at=row["updated_at"],
            last_synced_at=row["last_synced_at"],
            deleted_at=row["deleted_at"],
        )
