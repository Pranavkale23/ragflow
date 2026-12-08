from __future__ import annotations

from pathlib import Path

from src.pipeline.connectors import (
    ChangelogConnector,
    SaaSDocsConnector,
    SupportTicketsConnector,
)
from src.pipeline.models import SourceType


def test_sample_connectors_extract_expected_sources() -> None:
    root = Path(__file__).resolve().parent.parent / "data" / "sample_sources"

    docs = SaaSDocsConnector(docs_dir=root / "docs").fetch_documents()
    tickets = SupportTicketsConnector(tickets_path=root / "tickets" / "support_tickets.json").fetch_documents()
    changelogs = ChangelogConnector(changelog_path=root / "changelogs" / "changelog.md").fetch_documents()

    assert len(docs) == 3
    assert all(d.source_type == SourceType.SAAS_DOCS for d in docs)

    assert len(tickets) == 2
    assert {t.external_id for t in tickets} == {"ticket:SUP-1042", "ticket:SUP-1089"}

    assert len(changelogs) == 2
    assert {c.external_id for c in changelogs} == {"changelog:v2.4.0", "changelog:v2.3.2"}


def test_changelog_rss_xml_parsing() -> None:
    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Changelog</title>
        <item>
          <title>Release v2.5.0</title>
          <link>https://acmecloud.io/changelog#v2.5.0</link>
          <guid>v2.5.0</guid>
          <description>&lt;p&gt;Added pgvector HNSW indexing.&lt;/p&gt;</description>
        </item>
      </channel>
    </rss>"""
    docs = ChangelogConnector.parse_rss_xml(rss)
    assert len(docs) == 1
    assert docs[0].external_id == "changelog:v2.5.0"
    assert docs[0].content_format == "html"
