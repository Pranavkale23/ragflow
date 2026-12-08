"""Abstract storage interface for the RAG & AI Feature Store."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from src.pipeline.models import (
    CleanedDocument,
    CostRecord,
    EmbeddedChunk,
    SourceType,
    StoredDocument,
    SyncRunSummary,
)


class RetrievedChunk(BaseModel):
    """Chunk returned by vector similarity search with source provenance."""

    chunk_id: int
    document_id: int
    source_type: SourceType
    external_id: str
    title: str
    url: str
    version: int
    section_heading: str
    content: str
    token_count: int
    similarity: float
    metadata: dict[str, Any]


class FeatureStoreBackend(ABC):
    """Unified interface implemented by PostgreSQL+pgvector and SQLite backends."""

    def close(self) -> None:
        """Optional cleanup hook for storage connections."""

    @abstractmethod
    def init_schema(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def list_documents(
        self,
        source_type: SourceType | None = None,
        include_deleted: bool = True,
    ) -> list[StoredDocument]:
        raise NotImplementedError

    @abstractmethod
    def upsert_document_with_chunks(
        self,
        doc: CleanedDocument,
        embedded_chunks: list[EmbeddedChunk],
        existing: StoredDocument | None = None,
    ) -> tuple[StoredDocument, int, int]:
        """Insert or atomically replace chunks for a document. Returns (stored_doc, written, removed)."""
        raise NotImplementedError

    @abstractmethod
    def mark_documents_deleted(self, docs: list[StoredDocument]) -> int:
        """Soft-delete document records and purge their chunks. Returns chunks removed."""
        raise NotImplementedError

    @abstractmethod
    def count_tokens_for_documents(self, doc_ids: list[int]) -> int:
        """Sum stored chunk tokens for the given document IDs (for CDC savings metrics)."""
        raise NotImplementedError

    @abstractmethod
    def search_similar_chunks(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        source_type: SourceType | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks exclusively from ACTIVE documents."""
        raise NotImplementedError

    @abstractmethod
    def record_sync_run(self, summary: SyncRunSummary) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_sync_runs(self, limit: int = 50) -> list[SyncRunSummary]:
        raise NotImplementedError

    @abstractmethod
    def log_cost(self, record: CostRecord) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_cost_logs(self, limit: int = 100) -> list[CostRecord]:
        raise NotImplementedError

    @abstractmethod
    def get_cost_summary(self) -> dict[str, Any]:
        raise NotImplementedError
