"""Change Data Capture (CDC) planner that detects NEW, UPDATED, UNCHANGED, and DELETED docs."""

from __future__ import annotations

from src.pipeline.models import (
    CDCPlan,
    CleanedDocument,
    DocumentStatus,
    SourceType,
    StoredDocument,
)


class CDCPlanner:
    """Compares current upstream snapshots against stored document registry state."""

    @staticmethod
    def build_plan(
        source_type: SourceType,
        incoming_docs: list[CleanedDocument],
        existing_docs: list[StoredDocument],
    ) -> CDCPlan:
        existing_by_id: dict[str, StoredDocument] = {
            doc.external_id: doc for doc in existing_docs
        }
        seen_ids: set[str] = set()

        new_docs: list[CleanedDocument] = []
        updated_docs: list[tuple[CleanedDocument, StoredDocument]] = []
        unchanged_docs: list[StoredDocument] = []

        for doc in incoming_docs:
            # Deduplicate if an upstream feed emits duplicate external_ids in one pull
            if doc.external_id in seen_ids:
                continue
            seen_ids.add(doc.external_id)

            existing = existing_by_id.get(doc.external_id)
            if existing is None:
                new_docs.append(doc)
            elif existing.status == DocumentStatus.DELETED:
                # Document was previously deleted and has now reappeared upstream
                updated_docs.append((doc, existing))
            elif existing.content_hash != doc.content_hash:
                updated_docs.append((doc, existing))
            else:
                unchanged_docs.append(existing)

        deleted_docs: list[StoredDocument] = [
            existing
            for existing in existing_docs
            if existing.status == DocumentStatus.ACTIVE and existing.external_id not in seen_ids
        ]

        return CDCPlan(
            source_type=source_type,
            new_docs=new_docs,
            updated_docs=updated_docs,
            unchanged_docs=unchanged_docs,
            deleted_docs=deleted_docs,
        )
