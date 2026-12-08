"""Token & API cost calculation and persistent audit logging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from src.pipeline.models import CostRecord


@dataclass(frozen=True)
class ModelPricing:
    input_per_1m: float
    output_per_1m: float = 0.0


# Public OpenAI API rates (USD per 1,000,000 tokens)
MODEL_PRICING_PER_1M: dict[str, ModelPricing] = {
    "text-embedding-3-small": ModelPricing(input_per_1m=0.02, output_per_1m=0.0),
    "text-embedding-3-large": ModelPricing(input_per_1m=0.13, output_per_1m=0.0),
    "text-embedding-ada-002": ModelPricing(input_per_1m=0.10, output_per_1m=0.0),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, output_per_1m=0.60),
    "gpt-4o": ModelPricing(input_per_1m=2.50, output_per_1m=10.00),
    "gpt-4.1-mini": ModelPricing(input_per_1m=0.40, output_per_1m=1.60),
    "gpt-4.1": ModelPricing(input_per_1m=2.00, output_per_1m=8.00),
}


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int = 0,
) -> float:
    """Compute exact USD cost for an API call given token counts."""
    pricing = MODEL_PRICING_PER_1M.get(model)
    if pricing is None:
        # Sensible fallback for custom/compatible models
        pricing = ModelPricing(input_per_1m=0.15, output_per_1m=0.60)
    input_cost = (max(0, prompt_tokens) / 1_000_000.0) * pricing.input_per_1m
    output_cost = (max(0, completion_tokens) / 1_000_000.0) * pricing.output_per_1m
    return round(input_cost + output_cost, 8)


class CostStoreProtocol(Protocol):
    def log_cost(self, record: CostRecord) -> None: ...


class CostTracker:
    """Tracks and persists OpenAI embedding and chat completion token costs."""

    def __init__(self, store: CostStoreProtocol | None = None) -> None:
        self.store = store

    def record_usage(
        self,
        run_id: str,
        operation_type: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> CostRecord:
        total_tokens = max(0, prompt_tokens) + max(0, completion_tokens)
        cost_usd = calculate_cost_usd(model, prompt_tokens, completion_tokens)
        record = CostRecord(
            run_id=run_id,
            operation_type=operation_type,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            metadata=metadata or {},
        )
        if self.store is not None:
            self.store.log_cost(record)
        return record
