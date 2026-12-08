from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.bot.api import create_app
from src.config import Settings
from src.pipeline.storage import SQLiteFeatureStore


def test_fastapi_sync_ask_and_metrics_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        STORE_BACKEND="sqlite",
        SQLITE_DB_PATH=str(tmp_path / "api_test.db"),
        EMBEDDING_PROVIDER="mock",
        CHAT_PROVIDER="mock",
    )
    store = SQLiteFeatureStore(settings.sqlite_db_path)
    app = create_app(settings=settings, store=store)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        sync_resp = client.post("/sync/trigger", json={})
        assert sync_resp.status_code == 200
        runs = sync_resp.json()
        assert len(runs) == 3
        assert sum(r["docs_new"] for r in runs) == 7

        ask_resp = client.post(
            "/ask",
            json={"question": "How do webhook signature verification and retries work?", "top_k": 3},
        )
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["tokens_used"] > 0
        assert len(body["citations"]) >= 1

        docs_resp = client.get("/documents")
        assert docs_resp.status_code == 200
        assert len(docs_resp.json()) == 7

        costs_resp = client.get("/metrics/costs")
        assert costs_resp.status_code == 200
        assert costs_resp.json()["summary"]["total_calls"] > 0
