from __future__ import annotations

from src.pipeline.llm import CostTracker, calculate_cost_usd
from src.pipeline.storage import SQLiteFeatureStore


def test_calculate_cost_usd_for_embedding_and_chat_models() -> None:
    # 1,000,000 tokens on text-embedding-3-small = $0.02
    assert calculate_cost_usd("text-embedding-3-small", prompt_tokens=1_000_000) == 0.02
    # 1,000,000 input ($0.15) + 1,000,000 output ($0.60) on gpt-4o-mini = $0.75
    assert (
        calculate_cost_usd("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000)
        == 0.75
    )


def test_cost_tracker_persists_and_aggregates_logs() -> None:
    store = SQLiteFeatureStore(":memory:")
    store.init_schema()
    tracker = CostTracker(store=store)

    tracker.record_usage(
        run_id="sync-1",
        operation_type="embedding",
        model="text-embedding-3-small",
        prompt_tokens=5000,
    )
    tracker.record_usage(
        run_id="query-1",
        operation_type="chat",
        model="gpt-4o-mini",
        prompt_tokens=1000,
        completion_tokens=200,
    )

    summary = store.get_cost_summary()
    assert summary["total_calls"] == 2
    assert summary["total_tokens"] == 6200
    assert summary["total_cost_usd"] > 0
    assert len(summary["breakdown"]) == 2
