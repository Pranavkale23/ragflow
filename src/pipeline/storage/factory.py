"""Factory for instantiating the configured FeatureStoreBackend."""

from __future__ import annotations

from src.config import Settings, get_settings
from src.pipeline.storage.base import FeatureStoreBackend
from src.pipeline.storage.pgvector_store import PgVectorStore
from src.pipeline.storage.sqlite_store import SQLiteFeatureStore


def create_store(settings: Settings | None = None) -> FeatureStoreBackend:
    cfg = settings or get_settings()
    if cfg.store_backend == "sqlite":
        db_path = (
            ":memory:"
            if cfg.sqlite_db_path == ":memory:"
            else cfg.resolve_path(cfg.sqlite_db_path)
        )
        return SQLiteFeatureStore(db_path=db_path)
    return PgVectorStore(database_url=cfg.database_url)
