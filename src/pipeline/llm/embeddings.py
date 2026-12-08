"""Embedding service supporting OpenAI embeddings and deterministic offline test embeddings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from openai import OpenAI

from src.pipeline.models import EmbeddedChunk, TextChunk
from src.pipeline.processing.tokenizer import load_tokenizer


@dataclass
class EmbeddingBatchResult:
    embeddings: list[list[float]]
    total_tokens: int
    model: str


class EmbeddingService:
    """Generates dense vector embeddings using OpenAI API (or deterministic mock for tests)."""

    def __init__(
        self,
        provider: str = "openai",
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        api_key: str = "",
        batch_size: int = 64,
    ) -> None:
        self.provider = provider
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._encoding = load_tokenizer("cl100k_base")
        self._client: OpenAI | None = None
        if self.provider == "openai":
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai. "
                    "Set OPENAI_API_KEY in .env or use EMBEDDING_PROVIDER=mock for offline testing."
                )
            self._client = OpenAI(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> EmbeddingBatchResult:
        if not texts:
            return EmbeddingBatchResult(embeddings=[], total_tokens=0, model=self.model)

        if self.provider == "mock":
            vectors = [self._deterministic_vector(t, self.dimensions) for t in texts]
            tokens = sum(len(self._encoding.encode(t)) for t in texts)
            return EmbeddingBatchResult(
                embeddings=vectors,
                total_tokens=tokens,
                model=self.model,
            )

        assert self._client is not None
        all_vectors: list[list[float]] = []
        total_tokens = 0

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = self._client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions if self.model.startswith("text-embedding-3") else None,
            )
            ordered = sorted(resp.data, key=lambda item: item.index)
            all_vectors.extend(item.embedding for item in ordered)
            if resp.usage:
                total_tokens += int(resp.usage.total_tokens)
            else:
                total_tokens += sum(len(self._encoding.encode(t)) for t in batch)

        return EmbeddingBatchResult(
            embeddings=all_vectors,
            total_tokens=total_tokens,
            model=self.model,
        )

    def embed_chunks(self, chunks: list[TextChunk]) -> tuple[list[EmbeddedChunk], int]:
        if not chunks:
            return [], 0
        texts = [c.content for c in chunks]
        result = self.embed_texts(texts)
        embedded = [
            EmbeddedChunk(chunk=chunk, embedding=vec)
            for chunk, vec in zip(chunks, result.embeddings, strict=True)
        ]
        return embedded, result.total_tokens

    @staticmethod
    def _deterministic_vector(text: str, dimensions: int) -> list[float]:
        """Generates a reproducible unit-normalized semantic-hashed vector for offline tests."""
        vec = np.zeros(dimensions, dtype=np.float32)
        tokens = [tok.strip(".,:;!?()[]{}\"'").lower() for tok in text.split()]
        tokens = [t for t in tokens if t]
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx1 = int.from_bytes(digest[0:4], "big") % dimensions
            idx2 = int.from_bytes(digest[4:8], "big") % dimensions
            sign1 = 1.0 if digest[8] % 2 == 0 else -1.0
            sign2 = 1.0 if digest[9] % 2 == 0 else -1.0
            vec[idx1] += sign1
            vec[idx2] += 0.5 * sign2

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()
