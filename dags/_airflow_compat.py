"""Compatibility loader for Apache Airflow TaskFlow decorators.

Uses real `airflow.decorators` inside Airflow containers and falls back to
lightweight dry-run proxies when inspecting/testing DAGs on local Windows machines.
"""

from __future__ import annotations

from typing import Any

try:
    from airflow.decorators import dag, task  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
except ImportError:  # pragma: no cover - local fallback when Airflow is not installed

    class _LocalTaskProxy:
        def __init__(self, fn: Any, task_id: str | None = None) -> None:
            self.fn = fn
            self.task_id = task_id or fn.__name__

        def override(self, *, task_id: str | None = None, **_kwargs: Any) -> "_LocalTaskProxy":
            return _LocalTaskProxy(self.fn, task_id=task_id or self.task_id)

        def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {"task_id": self.task_id, "args": args, "kwargs": kwargs}

    def dag(*_args: Any, **_kwargs: Any) -> Any:
        def _decorator(fn: Any) -> Any:
            return fn

        return _decorator

    def task(*_args: Any, **_kwargs: Any) -> Any:
        def _decorator(fn: Any) -> _LocalTaskProxy:
            return _LocalTaskProxy(fn)

        return _decorator
