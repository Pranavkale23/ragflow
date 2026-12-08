"""Cleans raw HTML/Markdown/ticket text and redacts customer PII before embedding."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from src.pipeline.connectors.base import compute_content_hash
from src.pipeline.models import CleanedDocument, SourceDocument


class TextCleaner:
    """Normalizes unstructured SaaS content and strips PII (emails, keys, phones)."""

    _EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    _API_KEY_RE = re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{12,}|pk_(?:live|test)_[A-Za-z0-9]{10,}|Bearer\s+[A-Za-z0-9._-]{16,})\b"
    )
    _PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    _MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

    def __init__(self, redact_pii: bool = True) -> None:
        self.redact_pii = redact_pii

    def clean_document(self, doc: SourceDocument) -> CleanedDocument:
        text = doc.raw_content
        if doc.content_format == "html":
            text = self._html_to_text(text)

        text = self._normalize_whitespace(text)

        redactions = 0
        if self.redact_pii:
            text, redactions = self._redact_pii(text)

        content_hash = compute_content_hash(doc.title, text, doc.metadata)
        return CleanedDocument(
            source_type=doc.source_type,
            external_id=doc.external_id,
            title=doc.title.strip(),
            url=doc.url,
            cleaned_text=text,
            content_hash=content_hash,
            pii_redactions=redactions,
            metadata={**doc.metadata, "pii_redactions": redactions},
            updated_at=doc.updated_at,
        )

    @staticmethod
    def _html_to_text(html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
            tag.decompose()

        lines: list[str] = []
        for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "code"]):
            # Avoid duplicating nested code blocks inside <pre>
            if elem.name == "code" and elem.parent and elem.parent.name == "pre":
                continue
            txt = elem.get_text(" ", strip=True)
            if not txt:
                continue
            if elem.name in {"h1", "h2", "h3", "h4"}:
                level = int(elem.name[1])
                lines.append(f"{'#' * level} {txt}")
            elif elem.name == "li":
                lines.append(f"- {txt}")
            else:
                lines.append(txt)

        if not lines:
            return soup.get_text("\n", strip=True)
        return "\n\n".join(lines)

    @classmethod
    def _normalize_whitespace(cls, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned_lines = [cls._MULTI_SPACE_RE.sub(" ", line).rstrip() for line in text.splitlines()]
        joined = "\n".join(cleaned_lines).strip()
        return cls._MULTI_NEWLINE_RE.sub("\n\n", joined)

    @classmethod
    def _redact_pii(cls, text: str) -> tuple[str, int]:
        count = 0
        text, n = cls._API_KEY_RE.subn("[REDACTED_TOKEN]", text)
        count += n
        text, n = cls._EMAIL_RE.subn("[REDACTED_EMAIL]", text)
        count += n
        text, n = cls._PHONE_RE.subn("[REDACTED_PHONE]", text)
        count += n
        return text, count
