"""Vector and metadata storage backends (pgvector + local SQLite test backend)."""

from .base import FeatureStoreBackend, RetrievedChunk
from .factory import create_store
from .pgvector_store import PgVectorStore
from .sqlite_store import SQLiteFeatureStore

__all__ = [
    "FeatureStoreBackend",
    "PgVectorStore",
    "RetrievedChunk",
    "SQLiteFeatureStore",
    "create_store",
]
