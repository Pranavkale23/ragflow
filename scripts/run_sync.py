"""CLI entrypoint to run the RAG Feature Store ingestion & CDC pipeline."""

from __future__ import annotations

import argparse
import json

from src.config import get_settings
from src.pipeline.models import SourceType
from src.pipeline.sync import PipelineRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run incremental CDC ingestion into the RAG Feature Store."
    )
    parser.add_argument(
        "--source",
        choices=[s.value for s in SourceType],
        action="append",
        help="Optional source type(s) to sync. Defaults to all sources.",
    )
    args = parser.parse_args()

    settings = get_settings()
    runner = PipelineRunner(settings=settings)
    source_types = [SourceType(s) for s in args.source] if args.source else None
    summaries = runner.sync_all(source_types=source_types)
    print(json.dumps([s.model_dump(mode="json") for s in summaries], indent=2))


if __name__ == "__main__":
    main()
