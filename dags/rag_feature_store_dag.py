"""Hourly Apache Airflow DAG for the Automated RAG & AI Feature Store Pipeline.

Orchestrates:
1. Schema verification on PostgreSQL + pgvector
2. Parallel CDC ingestion across SaaS Docs, Support Tickets, and Changelogs
   (extract -> PII redaction -> SHA-256 diffing -> stale chunk pruning -> OpenAI embedding -> pgvector upsert)
3. Aggregated cost & freshness audit summary
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Ensure repo root (or /opt/airflow/project in Docker) is importable
PROJECT_ROOT = os.environ.get(
    "RAG_PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dags._airflow_compat import dag, task


DEFAULT_ARGS = {
    "owner": "data-engineering",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="rag_feature_store_hourly_ingestion",
    description="Continuously syncs SaaS docs, support tickets, and changelogs into pgvector with CDC & cost logging.",
    default_args=DEFAULT_ARGS,
    schedule="@hourly",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["rag", "feature-store", "pgvector", "cdc", "openai"],
)
def rag_feature_store_pipeline() -> None:
    @task()
    def ensure_feature_store_schema() -> bool:
        from src.config import get_settings
        from src.pipeline.storage import create_store

        store = create_store(get_settings())
        store.init_schema()
        return True

    @task()
    def sync_source(source_name: str, _ready: bool, **context: Any) -> dict[str, Any]:
        from src.config import get_settings
        from src.pipeline.connectors import (
            ChangelogConnector,
            SaaSDocsConnector,
            SupportTicketsConnector,
        )
        from src.pipeline.sync import PipelineRunner

        cfg = get_settings()
        runner = PipelineRunner(settings=cfg)
        connector_map = {
            "saas_docs": SaaSDocsConnector(
                docs_dir=cfg.resolve_path(cfg.saas_docs_dir),
                urls=cfg.parsed_docs_urls(),
            ),
            "support_tickets": SupportTicketsConnector(
                tickets_path=cfg.resolve_path(cfg.support_tickets_path),
                api_url=cfg.support_tickets_api_url,
            ),
            "changelogs": ChangelogConnector(
                changelog_path=cfg.resolve_path(cfg.changelog_path),
                rss_url=cfg.changelog_rss_url,
            ),
        }
        connector = connector_map[source_name]
        dag_run_id = context.get("run_id", "manual")
        summary = runner.sync_connector(
            connector, run_id=f"airflow-{dag_run_id}-{source_name}"
        )
        return summary.model_dump(mode="json")

    @task()
    def publish_pipeline_audit(run_summaries: list[dict[str, Any]]) -> dict[str, Any]:
        total_new = sum(r["docs_new"] for r in run_summaries)
        total_updated = sum(r["docs_updated"] for r in run_summaries)
        total_deleted = sum(r["docs_deleted"] for r in run_summaries)
        total_unchanged = sum(r["docs_unchanged"] for r in run_summaries)
        total_tokens = sum(r["tokens_used"] for r in run_summaries)
        total_saved = sum(r["tokens_saved_estimate"] for r in run_summaries)
        total_cost = round(sum(r["cost_usd"] for r in run_summaries), 8)

        audit = {
            "docs_new": total_new,
            "docs_updated": total_updated,
            "docs_deleted": total_deleted,
            "docs_unchanged": total_unchanged,
            "tokens_used": total_tokens,
            "tokens_saved_by_cdc": total_saved,
            "total_cost_usd": total_cost,
        }
        print(f"[RAG Feature Store Audit] {audit}")
        return audit

    schema_ready = ensure_feature_store_schema()
    docs_result = sync_source.override(task_id="sync_saas_docs")("saas_docs", schema_ready)
    tickets_result = sync_source.override(task_id="sync_support_tickets")(
        "support_tickets", schema_ready
    )
    changelog_result = sync_source.override(task_id="sync_changelogs")(
        "changelogs", schema_ready
    )
    publish_pipeline_audit([docs_result, tickets_result, changelog_result])


rag_feature_store_pipeline()
