from __future__ import annotations

import shutil
from pathlib import Path

from src.config import Settings
from src.pipeline.connectors import SaaSDocsConnector
from src.pipeline.models import DocumentStatus
from src.pipeline.storage import SQLiteFeatureStore
from src.pipeline.sync import PipelineRunner


def test_cdc_detects_new_unchanged_updated_and_deleted_docs(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    sample_docs = Path(__file__).resolve().parent.parent / "data" / "sample_sources" / "docs"
    shutil.copytree(sample_docs, docs_dir)

    settings = Settings(
        STORE_BACKEND="sqlite",
        SQLITE_DB_PATH=str(tmp_path / "test_cdc.db"),
        EMBEDDING_PROVIDER="mock",
        CHAT_PROVIDER="mock",
    )
    store = SQLiteFeatureStore(settings.sqlite_db_path)
    runner = PipelineRunner(settings=settings, store=store)
    connector = SaaSDocsConnector(docs_dir=docs_dir)

    # 1. Initial sync -> all 3 docs are NEW
    run1 = runner.sync_connector(connector, run_id="run-1")
    assert run1.docs_new == 3
    assert run1.docs_updated == 0
    assert run1.docs_deleted == 0
    assert run1.tokens_used > 0

    # 2. Second sync with no changes -> 3 UNCHANGED, 0 tokens billed!
    run2 = runner.sync_connector(connector, run_id="run-2")
    assert run2.docs_new == 0
    assert run2.docs_updated == 0
    assert run2.docs_unchanged == 3
    assert run2.docs_deleted == 0
    assert run2.tokens_used == 0
    assert run2.cost_usd == 0.0
    assert run2.tokens_saved_estimate > 0

    # 3. Update one doc + delete another doc -> stale chunks purged, only updated doc embedded
    (docs_dir / "rate_limits.md").write_text(
        "# API Rate Limits\n\nGrowth tier limit is now 9999 requests per minute.\n",
        encoding="utf-8",
    )
    (docs_dir / "api_authentication.md").unlink()

    run3 = runner.sync_connector(connector, run_id="run-3")
    assert run3.docs_new == 0
    assert run3.docs_updated == 1
    assert run3.docs_unchanged == 1
    assert run3.docs_deleted == 1
    assert run3.chunks_removed >= 2

    all_docs = {d.external_id: d for d in store.list_documents(include_deleted=True)}
    assert all_docs["doc:rate_limits.md"].version == 2
    assert all_docs["doc:rate_limits.md"].status == DocumentStatus.ACTIVE
    assert all_docs["doc:api_authentication.md"].status == DocumentStatus.DELETED
    assert all_docs["doc:api_authentication.md"].deleted_at is not None

    # Ensure vector search NEVER returns deleted doc or outdated text
    q_vec = runner.embedding_service.embed_texts(["Bearer token authentication 90 days"]).embeddings[0]
    hits = store.search_similar_chunks(q_vec, top_k=10)
    hit_ext_ids = {h.external_id for h in hits}
    assert "doc:api_authentication.md" not in hit_ext_ids
    assert all("1,200 requests/minute" not in h.content for h in hits)
