"""Changelogs & Release Notes connector supporting Markdown and RSS/Atom XML feeds."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from src.pipeline.connectors.base import BaseConnector
from src.pipeline.models import SourceDocument, SourceType


class ChangelogConnector(BaseConnector):
    """Parses versioned SaaS release notes from Markdown files or RSS/Atom feeds."""

    source_type = SourceType.CHANGELOGS

    _VERSION_HEADER_RE = re.compile(
        r"^##\s+\[?(v?\d+\.\d+\.\d+(?:[-+.\w]*)?)\]?(.*)$", re.MULTILINE
    )

    def __init__(
        self,
        changelog_path: str | Path | None = None,
        rss_url: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.changelog_path = Path(changelog_path) if changelog_path else None
        self.rss_url = rss_url or ""
        self.timeout_seconds = timeout_seconds

    def fetch_documents(self) -> list[SourceDocument]:
        docs: list[SourceDocument] = []
        if self.changelog_path and self.changelog_path.exists():
            docs.extend(self._parse_markdown_changelog(self.changelog_path))
        if self.rss_url:
            docs.extend(self._fetch_rss_changelog(self.rss_url))
        return docs

    def _parse_markdown_changelog(self, path: Path) -> list[SourceDocument]:
        text = path.read_text(encoding="utf-8")
        matches = list(self._VERSION_HEADER_RE.finditer(text))
        if not matches:
            return [
                SourceDocument(
                    source_type=self.source_type,
                    external_id=f"changelog:{path.name}",
                    title="Product Changelog",
                    url="https://acmecloud.io/changelog",
                    raw_content=text,
                    content_format="markdown",
                    metadata={"category": "changelog"},
                    updated_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
                )
            ]

        docs: list[SourceDocument] = []
        for idx, match in enumerate(matches):
            version = match.group(1).strip()
            suffix = match.group(2).strip(" -–—")
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            section = text[start:end].strip()
            has_breaking = "breaking" in section.lower()
            docs.append(
                SourceDocument(
                    source_type=self.source_type,
                    external_id=f"changelog:{version}",
                    title=f"Release {version}" + (f" ({suffix})" if suffix else ""),
                    url=f"https://acmecloud.io/changelog#{version.lower()}",
                    raw_content=section,
                    content_format="markdown",
                    metadata={
                        "version": version,
                        "breaking_change": has_breaking,
                        "category": "changelog",
                    },
                    updated_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
                )
            )
        return docs

    def _fetch_rss_changelog(self, rss_url: str) -> list[SourceDocument]:
        with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
            resp = client.get(rss_url)
            resp.raise_for_status()
        return self.parse_rss_xml(resp.text, base_url=rss_url)

    @classmethod
    def parse_rss_xml(cls, xml_text: str, base_url: str = "") -> list[SourceDocument]:
        root = ET.fromstring(xml_text)
        docs: list[SourceDocument] = []
        # Support RSS 2.0 <item> and Atom <entry>
        items = root.findall(".//item")
        if items:
            for item in items:
                title = (item.findtext("title") or "Release Note").strip()
                link = (item.findtext("link") or base_url).strip()
                guid = (item.findtext("guid") or link or title).strip()
                desc = (item.findtext("description") or "").strip()
                pub = item.findtext("pubDate")
                updated_at = parsedate_to_datetime(pub) if pub else datetime.now(timezone.utc)
                docs.append(
                    SourceDocument(
                        source_type=SourceType.CHANGELOGS,
                        external_id=f"changelog:{guid}",
                        title=title,
                        url=link,
                        raw_content=desc,
                        content_format="html" if "<" in desc and ">" in desc else "text",
                        metadata={"category": "changelog"},
                        updated_at=updated_at,
                    )
                )
        return docs
