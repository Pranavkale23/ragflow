"""FastAPI service exposing the AI Support Bot, CDC Sync trigger, and Cost/Freshness metrics."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.bot.rag_service import BotAnswer, SupportBotService
from src.config import Settings, get_settings
from src.pipeline.models import SourceType, StoredDocument, SyncRunSummary
from src.pipeline.storage import FeatureStoreBackend, create_store
from src.pipeline.sync import PipelineRunner


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=15)
    source_type: SourceType | None = None


class SyncTriggerRequest(BaseModel):
    source_types: list[SourceType] | None = None


def create_app(
    settings: Settings | None = None,
    store: FeatureStoreBackend | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    shared_store = store or create_store(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        shared_store.init_schema()
        yield

    app = FastAPI(
        title="Automated RAG & AI Feature Store API",
        version="1.0.0",
        description="AI Support Bot, Incremental CDC Sync Engine, and OpenAI Cost Observability API.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = shared_store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "store_backend": cfg.store_backend}

    @app.post("/ask", response_model=BotAnswer)
    def ask_bot(payload: AskRequest) -> BotAnswer:
        try:
            bot = SupportBotService(settings=cfg, store=shared_store)
            return bot.answer_question(
                question=payload.question,
                top_k=payload.top_k,
                source_type=payload.source_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/sync/trigger", response_model=list[SyncRunSummary])
    def trigger_sync(payload: SyncTriggerRequest | None = None) -> list[SyncRunSummary]:
        try:
            runner = PipelineRunner(settings=cfg, store=shared_store)
            source_types = payload.source_types if payload else None
            return runner.sync_all(source_types=source_types)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/documents", response_model=list[StoredDocument])
    def list_documents(
        source_type: SourceType | None = Query(default=None),
        include_deleted: bool = Query(default=True),
    ) -> list[StoredDocument]:
        return shared_store.list_documents(
            source_type=source_type, include_deleted=include_deleted
        )

    @app.get("/metrics/sync-runs", response_model=list[SyncRunSummary])
    def sync_runs(limit: int = Query(default=30, ge=1, le=200)) -> list[SyncRunSummary]:
        return shared_store.get_sync_runs(limit=limit)

    @app.get("/metrics/costs")
    def cost_metrics(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        summary = shared_store.get_cost_summary()
        logs = [r.model_dump(mode="json") for r in shared_store.get_cost_logs(limit=limit)]
        return {"summary": summary, "recent_logs": logs}

    return app


app = create_app()
