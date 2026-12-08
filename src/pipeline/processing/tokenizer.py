"""Tokenizer loader using tiktoken with an offline fallback for air-gapped environments."""

from __future__ import annotations

import re
from typing import Protocol


class TokenizerProtocol(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, tokens: list[int]) -> str: ...


class _OfflineRegexTokenizer:
    """Reversible word/punctuation tokenizer used when tiktoken BPE assets cannot be downloaded."""

    _TOKEN_RE = re.compile(r"\S+\s*")

    def __init__(self) -> None:
        self._id_to_str: list[str] = []
        self._str_to_id: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in self._TOKEN_RE.findall(text):
            tok_id = self._str_to_id.get(piece)
            if tok_id is None:
                tok_id = len(self._id_to_str)
                self._id_to_str.append(piece)
                self._str_to_id[piece] = tok_id
            ids.append(tok_id)
        return ids

    def decode(self, tokens: list[int]) -> str:
        return "".join(self._id_to_str[t] for t in tokens if 0 <= t < len(self._id_to_str))


def load_tokenizer(encoding_name: str = "cl100k_base") -> TokenizerProtocol:
    """Return tiktoken encoding when available, falling back cleanly offline."""
    try:
        import tiktoken

        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return _OfflineRegexTokenizer()
