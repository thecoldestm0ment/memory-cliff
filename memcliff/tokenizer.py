"""Tokenizer interface shared by document building and needle generation."""
from __future__ import annotations

from typing import Protocol


class Tokenizer(Protocol):
    def tokenize(self, text: str) -> list[int]: ...

    def detokenize(self, ids: list[int]) -> str: ...

    def apply_template(self, user_text: str) -> str: ...
