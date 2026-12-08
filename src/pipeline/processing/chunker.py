"""Token-aware section chunker powered by tiktoken."""

from __future__ import annotations

import re

from src.pipeline.models import CleanedDocument, TextChunk
from src.pipeline.processing.tokenizer import load_tokenizer


class TokenAwareChunker:
    """Splits cleaned documents into overlapping token-bounded chunks preserving section headings."""

    _HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)

    def __init__(
        self,
        chunk_size_tokens: int = 450,
        chunk_overlap_tokens: int = 60,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.encoding = load_tokenizer(encoding_name)

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def chunk_document(self, doc: CleanedDocument) -> list[TextChunk]:
        if not doc.cleaned_text.strip():
            return []

        sections = self._split_by_headings(doc.cleaned_text, default_heading=doc.title)
        chunks: list[TextChunk] = []
        chunk_idx = 0

        for heading, section_text in sections:
            section_tokens = self.encoding.encode(section_text)
            if not section_tokens:
                continue

            if len(section_tokens) <= self.chunk_size_tokens:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_idx,
                        content=section_text,
                        token_count=len(section_tokens),
                        section_heading=heading,
                        metadata={
                            **doc.metadata,
                            "title": doc.title,
                            "url": doc.url,
                            "source_type": doc.source_type.value,
                            "external_id": doc.external_id,
                            "section_heading": heading,
                        },
                    )
                )
                chunk_idx += 1
                continue

            step = self.chunk_size_tokens - self.chunk_overlap_tokens
            for start in range(0, len(section_tokens), step):
                window = section_tokens[start : start + self.chunk_size_tokens]
                chunk_text = self.encoding.decode(window).strip()
                if not chunk_text:
                    continue
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_idx,
                        content=chunk_text,
                        token_count=len(window),
                        section_heading=heading,
                        metadata={
                            **doc.metadata,
                            "title": doc.title,
                            "url": doc.url,
                            "source_type": doc.source_type.value,
                            "external_id": doc.external_id,
                            "section_heading": heading,
                        },
                    )
                )
                chunk_idx += 1
                if start + self.chunk_size_tokens >= len(section_tokens):
                    break

        return chunks

    @classmethod
    def _split_by_headings(cls, text: str, default_heading: str) -> list[tuple[str, str]]:
        matches = list(cls._HEADING_RE.finditer(text))
        if not matches:
            return [(default_heading, text.strip())]

        sections: list[tuple[str, str]] = []
        if matches[0].start() > 0:
            preamble = text[: matches[0].start()].strip()
            if preamble:
                sections.append((default_heading, preamble))

        for idx, match in enumerate(matches):
            heading = match.group(2).strip()
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            if body:
                sections.append((heading, body))
        return sections
