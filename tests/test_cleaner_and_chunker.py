from __future__ import annotations

from src.pipeline.models import SourceDocument, SourceType
from src.pipeline.processing import TextCleaner, TokenAwareChunker


def test_html_cleaning_strips_nav_footer_and_scripts() -> None:
    doc = SourceDocument(
        source_type=SourceType.SAAS_DOCS,
        external_id="doc:test",
        title="Webhooks",
        raw_content=(
            "<html><body><nav>Home | Pricing</nav>"
            "<script>alert('x')</script>"
            "<h1>Webhooks Guide</h1><p>Verify signatures.</p>"
            "<footer>Copyright</footer></body></html>"
        ),
        content_format="html",
    )
    cleaner = TextCleaner()
    cleaned = cleaner.clean_document(doc)

    assert "Home | Pricing" not in cleaned.cleaned_text
    assert "alert" not in cleaned.cleaned_text
    assert "Copyright" not in cleaned.cleaned_text
    assert "# Webhooks Guide" in cleaned.cleaned_text
    assert "Verify signatures." in cleaned.cleaned_text


def test_pii_redaction_masks_email_token_and_phone() -> None:
    doc = SourceDocument(
        source_type=SourceType.SUPPORT_TICKETS,
        external_id="ticket:SUP-1",
        title="Auth failure",
        raw_content=(
            "User alice@example.com called 415-555-1234 with key sk-live1234567890abcdef."
        ),
        content_format="text",
    )
    cleaner = TextCleaner(redact_pii=True)
    cleaned = cleaner.clean_document(doc)

    assert "alice@example.com" not in cleaned.cleaned_text
    assert "415-555-1234" not in cleaned.cleaned_text
    assert "sk-live1234567890abcdef" not in cleaned.cleaned_text
    assert "[REDACTED_EMAIL]" in cleaned.cleaned_text
    assert "[REDACTED_PHONE]" in cleaned.cleaned_text
    assert "[REDACTED_TOKEN]" in cleaned.cleaned_text
    assert cleaned.pii_redactions == 3


def test_token_aware_chunker_respects_max_tokens_and_headings() -> None:
    long_para = " ".join(["webhook"] * 220)
    doc = SourceDocument(
        source_type=SourceType.SAAS_DOCS,
        external_id="doc:long",
        title="Long Doc",
        raw_content=f"# Section One\n{long_para}\n\n## Section Two\nShort paragraph.",
        content_format="markdown",
    )
    cleaned = TextCleaner().clean_document(doc)
    chunker = TokenAwareChunker(chunk_size_tokens=80, chunk_overlap_tokens=15)
    chunks = chunker.chunk_document(cleaned)

    assert len(chunks) >= 3
    assert all(c.token_count <= 80 for c in chunks)
    assert chunks[0].section_heading == "Section One"
    assert chunks[-1].section_heading == "Section Two"
