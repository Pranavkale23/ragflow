"""End-to-end ingestion & CDC orchestration runner."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from src.config import Settings, get_settings
from src.pipeline.connectors import (
    BaseConnector,
    ChangelogConnector,
    SaaSDocsConnector,
    SupportTicketsConnector,
)
from src.pipeline.llm import CostTracker, EmbeddingService
from src.pipeline.models import CleanedDocument, SourceType, SyncRunSummary
from src.pipeline.processing import TextCleaner, TokenAwareChunker
from src.pipeline.storage import FeatureStoreBackend, create_store
from src.pipeline.sync.cdc import CDCPlanner


class PipelineRunner:
    """Runs incremental CDC syncs across SaaS docs, support tickets, and changelogs."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: FeatureStoreBackend | None = None,
        embedding_service: EmbeddingService | None = None,
        cleaner: TextCleaner | None = None,
        chunker: TokenAwareChunker | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or create_store(self.settings)
        self.store.init_schema()
        self.cleaner = cleaner or TextCleaner(redact_pii=True)
        self.chunker = chunker or TokenAwareChunker(
            chunk_size_tokens=self.settings.chunk_size_tokens,
            chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        self.embedding_service = embedding_service or EmbeddingService(
            provider=self.settings.embedding_provider,
            model=self.settings.openai_embedding_model,
            dimensions=self.settings.openai_embedding_dim,
            api_key=self.settings.openai_api_key,
        )
        self.cost_tracker = cost_tracker or CostTracker(store=self.store)

    def default_connectors(self) -> list[BaseConnector]:
        return [
            SaaSDocsConnector(
                docs_dir=self.settings.resolve_path(self.settings.saas_docs_dir),
                urls=self.settings.parsed_docs_urls(),
            ),
            SupportTicketsConnector(
                tickets_path=self.settings.resolve_path(self.settings.support_tickets_path),
                api_url=self.settings.support_tickets_api_url,
            ),
            ChangelogConnector(
                changelog_path=self.settings.resolve_path(self.settings.changelog_path),
                rss_url=self.settings.changelog_rss_url,
            ),
        ]

    def sync_connector(
        self,
        connector: BaseConnector,
        run_id: str | None = None,
    ) -> SyncRunSummary:
        effective_run_id = run_id or f"sync-{connector.source_type.value}-{uuid.uuid4().hex[:8]}"
        started_at = datetime.now(timezone.utc)

        try:
            raw_docs = connector.fetch_documents()
            cleaned_docs = [self.cleaner.clean_document(doc) for doc in raw_docs]
            existing_docs = self.store.list_documents(
                source_type=connector.source_type, include_deleted=True
            )

            plan = CDCPlanner.build_plan(
                source_type=connector.source_type,
                incoming_docs=cleaned_docs,
                existing_docs=existing_docs,
            )

            chunks_removed = 0
            if plan.deleted_docs:
                chunks_removed += self.store.mark_documents_deleted(plan.deleted_docs)

            chunks_written = 0
            tokens_used = 0
            cost_usd = 0.0

            docs_to_process: list[tuple[CleanedDocument, object | None]] = [
                *((doc, None) for doc in plan.new_docs),
                *((doc, existing) for doc, existing in plan.updated_docs),
            ]

            for doc, existing in docs_to_process:
                chunks = self.chunker.chunk_document(doc)
                embedded_chunks, batch_tokens = self.embedding_service.embed_chunks(chunks)
                _, written, removed = self.store.upsert_document_with_chunks(
                    doc=doc,
                    embedded_chunks=embedded_chunks,
                    existing=existing,  # type: ignore[arg-type]
                )
                chunks_written += written
                chunks_removed += removed
                tokens_used += batch_tokens

                if batch_tokens > 0:
                    cost_record = self.cost_tracker.record_usage(
                        run_id=effective_run_id,
                        operation_type="embedding",
                        model=self.embedding_service.model,
                        prompt_tokens=batch_tokens,
                        completion_tokens=0,
                        metadata={
                            "source_type": connector.source_type.value,
                            "external_id": doc.external_id,
                            "action": "update" if existing else "new",
                        },
                    )
                    cost_usd += cost_record.cost_usd

            unchanged_ids = [d.id for d in plan.unchanged_docs]
            tokens_saved = self.store.count_tokens_for_documents(unchanged_ids)

            summary = SyncRunSummary(
                run_id=effective_run_id,
                source_type=connector.source_type.value,
                status="success",
                docs_new=len(plan.new_docs),
                docs_updated=len(plan.updated_docs),
                docs_unchanged=len(plan.unchanged_docs),
                docs_deleted=len(plan.deleted_docs),
                chunks_written=chunks_written,
                chunks_removed=chunks_removed,
                tokens_used=tokens_used,
                tokens_saved_estimate=tokens_saved,
                cost_usd=round(cost_usd, 8),
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
            )
            self.store.record_sync_run(summary)
            return summary

        except Exception as exc:
            summary = SyncRunSummary(
                run_id=effective_run_id,
                source_type=connector.source_type.value,
                status="failed",
                error_message=str(exc),
                started_at=started_at,
                finished_at=datetime.now(timezone.utc),
            )
            self.store.record_sync_run(summary)
            raise

    def sync_all(
        self,
        source_types: list[SourceType] | None = None,
    ) -> list[SyncRunSummary]:
        connectors = self.default_connectors()
        if source_types:
            allowed = set(source_types)
            connectors = [c for c in connectors if c.source_type in allowed]
        return [self.sync_connector(connector) for connector in connectors]
