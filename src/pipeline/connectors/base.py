"""Base connector interface and deterministic content hashing."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

from src.pipeline.models import SourceDocument, SourceType


def compute_content_hash(title: str, text: str, metadata: dict | None = None) -> str:
    """Compute a deterministic SHA-256 digest used for CDC change detection."""
    normalized = f"{title.strip()}\n---\n{text.strip()}"
    if metadata:
        # Include version/status fields if present so metadata changes can trigger updates
        tracked = {
            k: metadata[k]
            for k in sorted(metadata)
            if k in {"status", "version", "severity", "category"}
        }
        if tracked:
            normalized += f"\n---\n{tracked}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class BaseConnector(ABC):
    """Abstract base class for SaaS context source connectors."""

    source_type: SourceType

    @abstractmethod
    def fetch_documents(self) -> list[SourceDocument]:
        """Pull all currently active documents from the upstream source."""
        raise NotImplementedError
