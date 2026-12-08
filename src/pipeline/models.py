"""Typed domain models shared across connectors, CDC, embeddings, storage, and the AI bot."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    SAAS_DOCS = "saas_docs"
    SUPPORT_TICKETS = "support_tickets"
    CHANGELOGS = "changelogs"


class DocumentStatus(str, Enum):
    ACTIVE = "active"
    DELETED = "deleted"


class ChangeAction(str, Enum):
    NEW = "new"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    DELETED = "deleted"


class SourceDocument(BaseModel):
    """Normalized raw document pulled from an upstream SaaS source."""

    source_type: SourceType
    external_id: str
    title: str
    url: str = ""
    raw_content: str
    content_format: str = "markdown"  # markdown | html | text | json
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CleanedDocument(BaseModel):
    """Sanitized document ready for deterministic hashing, CDC, and chunking."""

    source_type: SourceType
    external_id: str
    title: str
    url: str = ""
    cleaned_text: str
    content_hash: str
    pii_redactions: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TextChunk(BaseModel):
    """Token-bounded chunk extracted from a cleaned document."""

    chunk_index: int
    content: str
    token_count: int
    section_heading: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EmbeddedChunk(BaseModel):
    """Chunk paired with its dense vector embedding."""

    chunk: TextChunk
    embedding: list[float]


class StoredDocument(BaseModel):
    """Document state stored in the feature store registry."""

    id: int
    source_type: SourceType
    external_id: str
    title: str
    url: str
    content_hash: str
    version: int
    status: DocumentStatus
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime
    last_synced_at: datetime
    deleted_at: datetime | None = None


class CDCItem(BaseModel):
    """Classification result for a single document during CDC diffing."""

    action: ChangeAction
    document: CleanedDocument | None = None
    existing_doc: StoredDocument | None = None


class CDCPlan(BaseModel):
    """Full diff plan between incoming snapshot and stored registry."""

    source_type: SourceType
    new_docs: list[CleanedDocument] = Field(default_factory=list)
    updated_docs: list[tuple[CleanedDocument, StoredDocument]] = Field(default_factory=list)
    unchanged_docs: list[StoredDocument] = Field(default_factory=list)
    deleted_docs: list[StoredDocument] = Field(default_factory=list)

    @property
    def total_seen(self) -> int:
        return len(self.new_docs) + len(self.updated_docs) + len(self.unchanged_docs)


class CostRecord(BaseModel):
    """Single OpenAI/LLM API usage & cost log entry."""

    run_id: str
    operation_type: str  # "embedding" | "chat"
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SyncRunSummary(BaseModel):
    """Execution audit summary for a pipeline run."""

    run_id: str
    source_type: str
    status: str  # "success" | "failed"
    docs_new: int = 0
    docs_updated: int = 0
    docs_unchanged: int = 0
    docs_deleted: int = 0
    chunks_written: int = 0
    chunks_removed: int = 0
    tokens_used: int = 0
    tokens_saved_estimate: int = 0
    cost_usd: float = 0.0
    error_message: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
