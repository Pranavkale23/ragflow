# Core data models and settings for the RAG Feature Store pipeline
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    store_backend: Literal["postgres", "sqlite"] = Field(
        default="postgres", alias="STORE_BACKEND"
    )
    database_url: str = Field(
        default="postgresql://raguser:ragpass@localhost:5432/rag_feature_store",
        alias="DATABASE_URL",
    )
    sqlite_db_path: str = Field(
        default="data/local_feature_store.db", alias="SQLITE_DB_PATH"
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL"
    )
    openai_embedding_dim: int = Field(default=1536, alias="OPENAI_EMBEDDING_DIM")
    openai_chat_model: str = Field(default="gpt-4o-mini", alias="OPENAI_CHAT_MODEL")

    embedding_provider: Literal["openai", "mock"] = Field(
        default="openai", alias="EMBEDDING_PROVIDER"
    )
    chat_provider: Literal["openai", "mock"] = Field(
        default="openai", alias="CHAT_PROVIDER"
    )

    chunk_size_tokens: int = Field(default=450, alias="CHUNK_SIZE_TOKENS")
    chunk_overlap_tokens: int = Field(default=60, alias="CHUNK_OVERLAP_TOKENS")

    saas_docs_dir: str = Field(default="data/sample_sources/docs", alias="SAAS_DOCS_DIR")
    saas_docs_urls: str = Field(default="", alias="SAAS_DOCS_URLS")
    support_tickets_path: str = Field(
        default="data/sample_sources/tickets/support_tickets.json",
        alias="SUPPORT_TICKETS_PATH",
    )
    support_tickets_api_url: str = Field(default="", alias="SUPPORT_TICKETS_API_URL")
    changelog_path: str = Field(
        default="data/sample_sources/changelogs/changelog.md", alias="CHANGELOG_PATH"
    )
    changelog_rss_url: str = Field(default="", alias="CHANGELOG_RSS_URL")

    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")

    def parsed_docs_urls(self) -> list[str]:
        return [u.strip() for u in self.saas_docs_urls.split(",") if u.strip()]

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parent.parent

    def resolve_path(self, path_str: str) -> Path:
        candidate = Path(path_str)
        if candidate.is_absolute() or candidate.exists():
            return candidate
        return self.project_root / candidate


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
