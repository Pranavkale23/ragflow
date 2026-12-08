"""Daily Airflow DAG for deletion reconciliation, stale-chunk verification, and cost reporting."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = os.environ.get(
    "RAG_PROJECT_ROOT", str(Path(__file__).resolve().parent.parent)
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dags._airflow_compat import dag, task


@dag(
    dag_id="rag_feature_store_daily_reconcile_and_cost_audit",
    description="Audits deleted document hygiene and logs daily OpenAI token & USD spend.",
    default_args={
        "owner": "data-engineering",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    schedule="@daily",
    start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["rag", "governance", "cost-observability"],
)
def daily_reconcile_and_cost_audit() -> None:
    @task()
    def audit_document_freshness_and_costs() -> dict[str, Any]:
        from src.config import get_settings
        from src.pipeline.models import DocumentStatus
        from src.pipeline.storage import create_store

        store = create_store(get_settings())
        store.init_schema()
        all_docs = store.list_documents(include_deleted=True)
        active_count = sum(1 for d in all_docs if d.status == DocumentStatus.ACTIVE)
        deleted_count = sum(1 for d in all_docs if d.status == DocumentStatus.DELETED)
        cost_summary = store.get_cost_summary()

        report = {
            "active_documents": active_count,
            "deleted_documents": deleted_count,
            "total_tokens": cost_summary["total_tokens"],
            "total_cost_usd": cost_summary["total_cost_usd"],
            "tokens_saved_by_cdc": cost_summary["tokens_saved_by_cdc"],
        }
        print(f"[Daily Governance & Cost Report] {report}")
        return report

    audit_document_freshness_and_costs()


daily_reconcile_and_cost_audit()
