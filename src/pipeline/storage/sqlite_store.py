"""Zero-dependency SQLite vector & metadata store for unit tests and local demos without Docker."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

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


class SQLiteFeatureStore(FeatureStoreBackend):
    """Local SQLite + cosine-similarity fallback matching PgVectorStore semantics."""

    def __init__(self, db_path: str | Path = "data/local_feature_store.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")

    def close(self) -> None:
        self._conn.close()

    def init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_type TEXT NOT NULL,
                external_id TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'active',
                metadata TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                last_synced_at TEXT NOT NULL,
                deleted_at TEXT NULL,
                UNIQUE(source_type, external_id)
            );

            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                section_heading TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                token_count INTEGER NOT NULL DEFAULT 0,
                embedding TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                UNIQUE(document_id, chunk_index)
            );

            CREATE TABLE IF NOT EXISTS sync_runs (
                run_id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL,
                status TEXT NOT NULL,
                docs_new INTEGER NOT NULL DEFAULT 0,
                docs_updated INTEGER NOT NULL DEFAULT 0,
                docs_unchanged INTEGER NOT NULL DEFAULT 0,
                docs_deleted INTEGER NOT NULL DEFAULT 0,
                chunks_written INTEGER NOT NULL DEFAULT 0,
                chunks_removed INTEGER NOT NULL DEFAULT 0,
                tokens_used INTEGER NOT NULL DEFAULT 0,
                tokens_saved_estimate INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                error_message TEXT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT NULL
            );

            CREATE TABLE IF NOT EXISTS api_cost_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                operation_type TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def list_documents(
        self,
        source_type: SourceType | None = None,
        include_deleted: bool = True,
    ) -> list[StoredDocument]:
        clauses: list[str] = []
        params: list[Any] = []
        if source_type is not None:
            clauses.append("source_type = ?")
            params.append(source_type.value)
        if not include_deleted:
            clauses.append("status = 'active'")
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM documents {where_sql} ORDER BY last_synced_at DESC, id DESC",
            params,
        ).fetchall()
        return [self._row_to_stored_doc(r) for r in rows]

    def upsert_document_with_chunks(
        self,
        doc: CleanedDocument,
        embedded_chunks: list[EmbeddedChunk],
        existing: StoredDocument | None = None,
    ) -> tuple[StoredDocument, int, int]:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn:
            if existing is None:
                cur = self._conn.execute(
                    """
                    INSERT INTO documents (
                        source_type, external_id, title, url, content_hash,
                        version, status, metadata, updated_at, last_synced_at, deleted_at
                    )
                    VALUES (?, ?, ?, ?, ?, 1, 'active', ?, ?, ?, NULL)
                    ON CONFLICT (source_type, external_id) DO UPDATE SET
                        title = excluded.title,
                        url = excluded.url,
                        content_hash = excluded.content_hash,
                        version = documents.version + 1,
                        status = 'active',
                        metadata = excluded.metadata,
                        updated_at = excluded.updated_at,
                        last_synced_at = excluded.last_synced_at,
                        deleted_at = NULL
                    """,
                    (
                        doc.source_type.value,
                        doc.external_id,
                        doc.title,
                        doc.url,
                        doc.content_hash,
                        json.dumps(doc.metadata),
                        doc.updated_at.isoformat(),
                        now_iso,
                    ),
                )
                doc_row = self._conn.execute(
                    "SELECT * FROM documents WHERE source_type = ? AND external_id = ?",
                    (doc.source_type.value, doc.external_id),
                ).fetchone()
            else:
                self._conn.execute(
                    """
                    UPDATE documents
                    SET title = ?, url = ?, content_hash = ?, version = version + 1,
                        status = 'active', metadata = ?, updated_at = ?,
                        last_synced_at = ?, deleted_at = NULL
                    WHERE id = ?
                    """,
                    (
                        doc.title,
                        doc.url,
                        doc.content_hash,
                        json.dumps(doc.metadata),
                        doc.updated_at.isoformat(),
                        now_iso,
                        existing.id,
                    ),
                )
                doc_row = self._conn.execute(
                    "SELECT * FROM documents WHERE id = ?", (existing.id,)
                ).fetchone()

            doc_id = int(doc_row["id"])
            del_cur = self._conn.execute(
                "DELETE FROM document_chunks WHERE document_id = ?", (doc_id,)
            )
            chunks_removed = del_cur.rowcount if del_cur.rowcount and del_cur.rowcount > 0 else 0

            for item in embedded_chunks:
                self._conn.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id, chunk_index, section_heading, content,
                        token_count, embedding, metadata, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc_id,
                        item.chunk.chunk_index,
                        item.chunk.section_heading,
                        item.chunk.content,
                        item.chunk.token_count,
                        json.dumps(item.embedding),
                        json.dumps(item.chunk.metadata),
                        now_iso,
                    ),
                )
        return self._row_to_stored_doc(doc_row), len(embedded_chunks), chunks_removed

    def mark_documents_deleted(self, docs: list[StoredDocument]) -> int:
        if not docs:
            return 0
        doc_ids = [d.id for d in docs]
        placeholders = ",".join("?" for _ in doc_ids)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn:
            del_cur = self._conn.execute(
                f"DELETE FROM document_chunks WHERE document_id IN ({placeholders})",
                doc_ids,
            )
            chunks_removed = del_cur.rowcount if del_cur.rowcount and del_cur.rowcount > 0 else 0
            self._conn.execute(
                f"""
                UPDATE documents
                SET status = 'deleted', deleted_at = ?, last_synced_at = ?
                WHERE id IN ({placeholders})
                """,
                [now_iso, now_iso, *doc_ids],
            )
        return chunks_removed

    def count_tokens_for_documents(self, doc_ids: list[int]) -> int:
        if not doc_ids:
            return 0
        placeholders = ",".join("?" for _ in doc_ids)
        row = self._conn.execute(
            f"SELECT COALESCE(SUM(token_count), 0) AS total FROM document_chunks WHERE document_id IN ({placeholders})",
            doc_ids,
        ).fetchone()
        return int(row["total"]) if row else 0

    def search_similar_chunks(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_type: SourceType | None = None,
    ) -> list[RetrievedChunk]:
        params: list[Any] = []
        source_clause = ""
        if source_type is not None:
            source_clause = "AND d.source_type = ?"
            params.append(source_type.value)

        rows = self._conn.execute(
            f"""
            SELECT c.id AS chunk_id, d.id AS document_id, d.source_type, d.external_id,
                   d.title, d.url, d.version, c.section_heading, c.content,
                   c.token_count, c.embedding, c.metadata
            FROM document_chunks c
            INNER JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'active'
            {source_clause}
            """,
            params,
        ).fetchall()

        q = np.array(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        scored: list[RetrievedChunk] = []
        for r in rows:
            vec = np.array(json.loads(r["embedding"]), dtype=np.float32)
            v_norm = float(np.linalg.norm(vec))
            sim = float(np.dot(q, vec) / (q_norm * v_norm)) if q_norm > 0 and v_norm > 0 else 0.0
            scored.append(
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
                    similarity=round(sim, 6),
                    metadata=json.loads(r["metadata"] or "{}"),
                )
            )
        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:top_k]

    def record_sync_run(self, summary: SyncRunSummary) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO sync_runs (
                    run_id, source_type, status, docs_new, docs_updated,
                    docs_unchanged, docs_deleted, chunks_written, chunks_removed,
                    tokens_used, tokens_saved_estimate, cost_usd, error_message,
                    started_at, finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    status = excluded.status,
                    docs_new = excluded.docs_new,
                    docs_updated = excluded.docs_updated,
                    docs_unchanged = excluded.docs_unchanged,
                    docs_deleted = excluded.docs_deleted,
                    chunks_written = excluded.chunks_written,
                    chunks_removed = excluded.chunks_removed,
                    tokens_used = excluded.tokens_used,
                    tokens_saved_estimate = excluded.tokens_saved_estimate,
                    cost_usd = excluded.cost_usd,
                    error_message = excluded.error_message,
                    finished_at = excluded.finished_at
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
                    summary.started_at.isoformat(),
                    summary.finished_at.isoformat() if summary.finished_at else None,
                ),
            )

    def get_sync_runs(self, limit: int = 50) -> list[SyncRunSummary]:
        rows = self._conn.execute(
            "SELECT * FROM sync_runs ORDER BY started_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            SyncRunSummary(
                run_id=r["run_id"],
                source_type=r["source_type"],
                status=r["status"],
                docs_new=r["docs_new"],
                docs_updated=r["docs_updated"],
                docs_unchanged=r["docs_unchanged"],
                docs_deleted=r["docs_deleted"],
                chunks_written=r["chunks_written"],
                chunks_removed=r["chunks_removed"],
                tokens_used=r["tokens_used"],
                tokens_saved_estimate=r["tokens_saved_estimate"],
                cost_usd=r["cost_usd"],
                error_message=r["error_message"],
                started_at=datetime.fromisoformat(r["started_at"]),
                finished_at=datetime.fromisoformat(r["finished_at"]) if r["finished_at"] else None,
            )
            for r in rows
        ]

    def log_cost(self, record: CostRecord) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO api_cost_logs (
                    run_id, operation_type, model, prompt_tokens,
                    completion_tokens, total_tokens, cost_usd, metadata, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    record.created_at.isoformat(),
                ),
            )

    def get_cost_logs(self, limit: int = 100) -> list[CostRecord]:
        rows = self._conn.execute(
            "SELECT * FROM api_cost_logs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            CostRecord(
                run_id=r["run_id"],
                operation_type=r["operation_type"],
                model=r["model"],
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                total_tokens=r["total_tokens"],
                cost_usd=r["cost_usd"],
                metadata=json.loads(r["metadata"] or "{}"),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    def get_cost_summary(self) -> dict[str, Any]:
        totals = self._conn.execute(
            """
            SELECT COALESCE(SUM(total_tokens), 0) AS total_tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                   COUNT(*) AS total_calls
            FROM api_cost_logs
            """
        ).fetchone()
        breakdown_rows = self._conn.execute(
            """
            SELECT operation_type, model,
                   COALESCE(SUM(total_tokens), 0) AS tokens,
                   COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                   COUNT(*) AS calls
            FROM api_cost_logs
            GROUP BY operation_type, model
            ORDER BY cost_usd DESC
            """
        ).fetchall()
        saved_row = self._conn.execute(
            "SELECT COALESCE(SUM(tokens_saved_estimate), 0) AS saved FROM sync_runs"
        ).fetchone()
        return {
            "total_tokens": int(totals["total_tokens"]),
            "total_cost_usd": round(float(totals["total_cost_usd"]), 8),
            "total_calls": int(totals["total_calls"]),
            "tokens_saved_by_cdc": int(saved_row["saved"]) if saved_row else 0,
            "breakdown": [dict(r) for r in breakdown_rows],
        }

    @staticmethod
    def _row_to_stored_doc(row: sqlite3.Row) -> StoredDocument:
        return StoredDocument(
            id=int(row["id"]),
            source_type=SourceType(row["source_type"]),
            external_id=row["external_id"],
            title=row["title"],
            url=row["url"],
            content_hash=row["content_hash"],
            version=int(row["version"]),
            status=DocumentStatus(row["status"]),
            metadata=json.loads(row["metadata"] or "{}"),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_synced_at=datetime.fromisoformat(row["last_synced_at"]),
            deleted_at=datetime.fromisoformat(row["deleted_at"]) if row["deleted_at"] else None,
        )
