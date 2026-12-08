"""Grounded AI Support Bot service querying active-only chunks from pgvector and logging costs."""

from __future__ import annotations

import uuid

from openai import OpenAI
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.pipeline.llm import CostTracker, EmbeddingService
from src.pipeline.models import SourceType
from src.pipeline.processing.tokenizer import load_tokenizer
from src.pipeline.storage import FeatureStoreBackend, RetrievedChunk, create_store


class Citation(BaseModel):
    index: int
    title: str
    source_type: SourceType
    external_id: str
    url: str
    version: int
    similarity: float


class BotAnswer(BaseModel):
    query_id: str
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    tokens_used: int = 0
    cost_usd: float = 0.0


class SupportBotService:
    """Retrieves active-only SaaS context and generates cited answers with full cost tracking."""

    SYSTEM_PROMPT = (
        "You are an accurate SaaS Technical Support AI Assistant. "
        "Answer the user's question ONLY using the provided verified context chunks. "
        "Always cite sources using [1], [2], etc. matching the context headers. "
        "If the context does not contain the answer, clearly say you do not have enough up-to-date information."
    )

    def __init__(
        self,
        settings: Settings | None = None,
        store: FeatureStoreBackend | None = None,
        embedding_service: EmbeddingService | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or create_store(self.settings)
        self.embedding_service = embedding_service or EmbeddingService(
            provider=self.settings.embedding_provider,
            model=self.settings.openai_embedding_model,
            dimensions=self.settings.openai_embedding_dim,
            api_key=self.settings.openai_api_key,
        )
        self.cost_tracker = cost_tracker or CostTracker(store=self.store)
        self._encoding = load_tokenizer("cl100k_base")
        self._chat_client: OpenAI | None = None
        if self.settings.chat_provider == "openai":
            if not self.settings.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required when CHAT_PROVIDER=openai. "
                    "Set OPENAI_API_KEY in .env or use CHAT_PROVIDER=mock for offline testing."
                )
            self._chat_client = OpenAI(api_key=self.settings.openai_api_key)

    def answer_question(
        self,
        question: str,
        top_k: int = 4,
        source_type: SourceType | None = None,
    ) -> BotAnswer:
        query_id = f"query-{uuid.uuid4().hex[:8]}"
        embed_res = self.embedding_service.embed_texts([question])
        embed_cost = self.cost_tracker.record_usage(
            run_id=query_id,
            operation_type="embedding",
            model=self.embedding_service.model,
            prompt_tokens=embed_res.total_tokens,
            completion_tokens=0,
            metadata={"purpose": "query_embedding"},
        )

        chunks = self.store.search_similar_chunks(
            query_embedding=embed_res.embeddings[0],
            top_k=top_k,
            source_type=source_type,
        )

        citations = [
            Citation(
                index=idx,
                title=chunk.title,
                source_type=chunk.source_type,
                external_id=chunk.external_id,
                url=chunk.url,
                version=chunk.version,
                similarity=chunk.similarity,
            )
            for idx, chunk in enumerate(chunks, start=1)
        ]

        if not chunks:
            return BotAnswer(
                query_id=query_id,
                question=question,
                answer="I could not find any active documentation, tickets, or changelogs matching your question.",
                citations=[],
                retrieved_chunks=[],
                tokens_used=embed_cost.total_tokens,
                cost_usd=embed_cost.cost_usd,
            )

        context_blocks = [
            f"[{idx}] {c.title} (source={c.source_type.value}, v{c.version}, section={c.section_heading})\n{c.content}"
            for idx, c in enumerate(chunks, start=1)
        ]
        user_prompt = (
            "Context:\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nCustomer Question: {question}\n\nProvide a concise, accurate answer with inline citations:"
        )

        if self.settings.chat_provider == "mock":
            answer_text = self._mock_grounded_answer(chunks)
            prompt_tokens = len(self._encoding.encode(self.SYSTEM_PROMPT + user_prompt))
            completion_tokens = len(self._encoding.encode(answer_text))
        else:
            assert self._chat_client is not None
            completion = self._chat_client.chat.completions.create(
                model=self.settings.openai_chat_model,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            answer_text = completion.choices[0].message.content or ""
            usage = completion.usage
            prompt_tokens = int(usage.prompt_tokens) if usage else len(self._encoding.encode(user_prompt))
            completion_tokens = (
                int(usage.completion_tokens) if usage else len(self._encoding.encode(answer_text))
            )

        chat_cost = self.cost_tracker.record_usage(
            run_id=query_id,
            operation_type="chat",
            model=self.settings.openai_chat_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            metadata={"top_k": len(chunks)},
        )

        return BotAnswer(
            query_id=query_id,
            question=question,
            answer=answer_text,
            citations=citations,
            retrieved_chunks=chunks,
            tokens_used=embed_cost.total_tokens + chat_cost.total_tokens,
            cost_usd=round(embed_cost.cost_usd + chat_cost.cost_usd, 8),
        )

    @staticmethod
    def _mock_grounded_answer(chunks: list[RetrievedChunk]) -> str:
        top = chunks[0]
        snippet = top.content[:400].strip()
        return f"Based on **{top.title}** (v{top.version}) [1]:\n\n{snippet}"
