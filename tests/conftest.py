"""Shared test helpers."""
from __future__ import annotations

import pytest


class WhitespaceTokenizer:
    """Fake tokenizer: one token per whitespace-separated word."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._words: list[str] = []

    def tokenize(self, text: str) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self._vocab:
                self._vocab[word] = len(self._words)
                self._words.append(word)
            ids.append(self._vocab[word])
        return ids

    def detokenize(self, ids: list[int]) -> str:
        return " ".join(self._words[i] for i in ids)

    def apply_template(self, user_text: str) -> str:
        return f"<user>{user_text}</user>"


@pytest.fixture
def tok() -> WhitespaceTokenizer:
    return WhitespaceTokenizer()
