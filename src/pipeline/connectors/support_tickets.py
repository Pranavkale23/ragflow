"""Support Tickets connector supporting JSON feeds and REST API endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from src.pipeline.connectors.base import BaseConnector
from src.pipeline.models import SourceDocument, SourceType


class SupportTicketsConnector(BaseConnector):
    """Ingests resolved/public SaaS support tickets and troubleshooting threads."""

    source_type = SourceType.SUPPORT_TICKETS

    def __init__(
        self,
        tickets_path: str | Path | None = None,
        api_url: str | None = None,
        api_token: str | None = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.tickets_path = Path(tickets_path) if tickets_path else None
        self.api_url = api_url or ""
        self.api_token = api_token or ""
        self.timeout_seconds = timeout_seconds

    def fetch_documents(self) -> list[SourceDocument]:
        records: list[dict[str, Any]] = []
        if self.tickets_path and self.tickets_path.exists():
            payload = json.loads(self.tickets_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                records.extend(payload.get("tickets", []))
            elif isinstance(payload, list):
                records.extend(payload)

        if self.api_url:
            headers = {"Accept": "application/json"}
            if self.api_token:
                headers["Authorization"] = f"Bearer {self.api_token}"
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                resp = client.get(self.api_url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict):
                    records.extend(data.get("tickets", data.get("results", [])))
                elif isinstance(data, list):
                    records.extend(data)

        return [self._to_source_document(rec) for rec in records]

    @staticmethod
    def _to_source_document(rec: dict[str, Any]) -> SourceDocument:
        ticket_id = str(rec["ticket_id"])
        subject = rec.get("subject", f"Ticket {ticket_id}")
        status = rec.get("status", "resolved")
        priority = rec.get("priority", "normal")
        product_area = rec.get("product_area", "general")
        tags = rec.get("tags", [])
        comments = rec.get("comments", [])

        body_parts = [
            f"Ticket ID: {ticket_id}",
            f"Status: {status} | Priority: {priority} | Area: {product_area}",
            f"Issue Summary: {rec.get('description', '').strip()}",
        ]
        if rec.get("resolution"):
            body_parts.append(f"Verified Resolution: {rec['resolution'].strip()}")
        if comments:
            thread = "\n".join(
                f"- [{c.get('role', 'agent')}] {c.get('body', '').strip()}" for c in comments
            )
            body_parts.append(f"Conversation Thread:\n{thread}")

        updated_raw = rec.get("updated_at")
        updated_at = (
            datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
            if isinstance(updated_raw, str)
            else datetime.now(timezone.utc)
        )

        return SourceDocument(
            source_type=SourceType.SUPPORT_TICKETS,
            external_id=f"ticket:{ticket_id}",
            title=f"[{ticket_id}] {subject}",
            url=rec.get("url", f"https://support.acmecloud.io/tickets/{ticket_id}"),
            raw_content="\n\n".join(body_parts),
            content_format="text",
            metadata={
                "ticket_id": ticket_id,
                "status": status,
                "priority": priority,
                "product_area": product_area,
                "tags": tags,
                "category": "support_ticket",
            },
            updated_at=updated_at,
        )
