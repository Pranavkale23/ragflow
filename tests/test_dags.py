from __future__ import annotations

import importlib


def test_airflow_dags_import_cleanly() -> None:
    hourly = importlib.import_module("dags.rag_feature_store_dag")
    daily = importlib.import_module("dags.reconcile_deletions_dag")
    assert hasattr(hourly, "rag_feature_store_pipeline")
    assert hasattr(daily, "daily_reconcile_and_cost_audit")
