"""SaaS Documentation connector supporting local Markdown/HTML directories and live HTTP URLs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from src.pipeline.connectors.base import BaseConnector
from src.pipeline.models import SourceDocument, SourceType


class SaaSDocsConnector(BaseConnector):
    """Extracts SaaS product documentation from local files and/or live documentation URLs."""

    source_type = SourceType.SAAS_DOCS

    def __init__(
        self,
        docs_dir: str | Path | None = None,
        urls: list[str] | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.docs_dir = Path(docs_dir) if docs_dir else None
        self.urls = urls or []
        self.timeout_seconds = timeout_seconds

    def fetch_documents(self) -> list[SourceDocument]:
        docs: list[SourceDocument] = []
        if self.docs_dir and self.docs_dir.exists():
            docs.extend(self._load_local_docs(self.docs_dir))
        if self.urls:
            docs.extend(self._scrape_urls(self.urls))
        return docs

    def _load_local_docs(self, root: Path) -> list[SourceDocument]:
        results: list[SourceDocument] = []
        supported_suffixes = {".md", ".markdown", ".html", ".htm", ".txt"}
        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in supported_suffixes:
                continue
            raw = file_path.read_text(encoding="utf-8")
            rel = file_path.relative_to(root).as_posix()
            suffix = file_path.suffix.lower()
            fmt = "html" if suffix in {".html", ".htm"} else (
                "markdown" if suffix in {".md", ".markdown"} else "text"
            )
            title = self._extract_title(raw, fmt, fallback=file_path.stem.replace("_", " ").title())
            mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
            results.append(
                SourceDocument(
                    source_type=self.source_type,
                    external_id=f"doc:{rel}",
                    title=title,
                    url=f"https://docs.acmecloud.io/{rel.rsplit('.', 1)[0]}",
                    raw_content=raw,
                    content_format=fmt,
                    metadata={"file_path": rel, "category": "documentation"},
                    updated_at=mtime,
                )
            )
        return results

    def _scrape_urls(self, urls: list[str]) -> list[SourceDocument]:
        results: list[SourceDocument] = []
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
            for url in urls:
                resp = client.get(url)
                resp.raise_for_status()
                content_type = resp.headers.get("content-type", "")
                fmt = "html" if "html" in content_type or "<html" in resp.text.lower() else "markdown"
                parsed = urlparse(url)
                slug = parsed.path.strip("/") or parsed.netloc
                title = self._extract_title(resp.text, fmt, fallback=slug)
                results.append(
                    SourceDocument(
                        source_type=self.source_type,
                        external_id=f"url:{url}",
                        title=title,
                        url=url,
                        raw_content=resp.text,
                        content_format=fmt,
                        metadata={"domain": parsed.netloc, "category": "documentation"},
                        updated_at=datetime.now(timezone.utc),
                    )
                )
        return results

    @staticmethod
    def _extract_title(raw: str, fmt: str, fallback: str) -> str:
        if fmt == "html":
            soup = BeautifulSoup(raw, "html.parser")
            if soup.title and soup.title.string:
                return soup.title.string.strip()
            h1 = soup.find("h1")
            if h1:
                return h1.get_text(" ", strip=True)
        else:
            for line in raw.splitlines():
                stripped = line.strip()
                if stripped.startswith("# "):
                    return stripped.lstrip("# ").strip()
        return fallback
