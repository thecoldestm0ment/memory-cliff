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


_ESSAY_PARAGRAPHS = (
    "When I was young I thought the best way to learn was to read every book in "
    "the library. That turned out to be wrong. Most of what you learn comes from "
    "trying to make things and noticing where they break. A good teacher can "
    "save you years, but only if you are already working on something.",
    "Startups are a strange kind of company. They grow fast because they have to. "
    "If a startup grows slowly it usually dies, and the founders often do not "
    "notice until it is too late. The hardest part is deciding what to build.",
    "Writing is a way of thinking. You start with a vague idea and the act of "
    "putting it into words forces you to discover what you actually believe. "
    "Sometimes the essay ends up arguing the opposite of what you planned. That "
    "is usually a sign that you learned something.",
    "Cities send messages. Some tell you to be richer, others tell you to be "
    "smarter or more famous. You hear the message whether you want to or not. "
    "It is worth choosing a city whose message you would like to hear.",
)


@pytest.fixture
def essays() -> list[str]:
    """Four short English essays of two paragraphs each (ordinary sentences)."""
    p = _ESSAY_PARAGRAPHS
    return [f"{p[i]}\n\n{p[(i + 1) % len(p)]}" for i in range(len(p))]
