"""End-to-end CDC simulation demonstrating initial load, update, deletion, and zero stale answers."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from src.bot.rag_service import SupportBotService
from src.config import Settings
from src.pipeline.connectors import SaaSDocsConnector
from src.pipeline.models import DocumentStatus
from src.pipeline.storage import SQLiteFeatureStore
from src.pipeline.sync import PipelineRunner


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        docs_dir = tmp_path / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        sample_docs = Path(__file__).resolve().parent.parent / "data" / "sample_sources" / "docs"
        shutil.copytree(sample_docs, docs_dir, dirs_exist_ok=True)

        settings = Settings(
            STORE_BACKEND="sqlite",
            SQLITE_DB_PATH=str(tmp_path / "demo.db"),
            EMBEDDING_PROVIDER="mock",
            CHAT_PROVIDER="mock",
        )
        store = SQLiteFeatureStore(settings.sqlite_db_path)
        runner = PipelineRunner(settings=settings, store=store)
        connector = SaaSDocsConnector(docs_dir=docs_dir)

        print("=== Phase 1: Initial Ingestion ===")
        s1 = runner.sync_connector(connector, run_id="demo-phase-1")
        print(s1.model_dump(mode="json"))

        print("\n=== Phase 2: Modify rate_limits.md & Delete api_authentication.md ===")
        (docs_dir / "rate_limits.md").write_text(
            "# API Rate Limits & Quotas\n\n## Tier Limits\n- **Growth**: 2,500 requests/minute (upgraded)\n",
            encoding="utf-8",
        )
        (docs_dir / "api_authentication.md").unlink()

        s2 = runner.sync_connector(connector, run_id="demo-phase-2")
        print(s2.model_dump(mode="json"))

        bot = SupportBotService(settings=settings, store=store)
        answer = bot.answer_question("What is the Growth tier API rate limit?")
        print("\n=== Bot Answer After Update ===")
        print(answer.answer)
        print("Citations:", [(c.title, f"v{c.version}") for c in answer.citations])

        deleted_docs = [
            d for d in store.list_documents(include_deleted=True) if d.status == DocumentStatus.DELETED
        ]
        print("\nDeleted documents tombstoned:", [d.external_id for d in deleted_docs])
        print("Cost Summary:", store.get_cost_summary())
        store.close()


if __name__ == "__main__":
    main()
