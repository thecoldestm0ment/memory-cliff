"""Tokenizer interface shared by document building and needle generation,
plus the bridge to a running llama-server."""
from __future__ import annotations

from typing import Protocol

from memcliff.server import local_session


class Tokenizer(Protocol):
    def tokenize(self, text: str) -> list[int]: ...

    def detokenize(self, ids: list[int]) -> str: ...

    def apply_template(self, user_text: str) -> str: ...


class ServerTokenizer:
    """Tokenizer backed by llama-server's /tokenize, /detokenize, /apply-template (on
    127.0.0.1: no proxy, server.local_session)."""

    def __init__(self, base_url: str, timeout_s: float = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._session = local_session()

    def _post(self, path: str, payload: dict) -> dict:
        resp = self._session.post(f"{self.base_url}{path}", json=payload,
                                  timeout=self.timeout_s)
        resp.raise_for_status()
        return resp.json()

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text, "add_special": False})["tokens"]

    def detokenize(self, ids: list[int]) -> str:
        return self._post("/detokenize", {"tokens": list(ids)})["content"]

    def apply_template(self, user_text: str) -> str:
        return self._post("/apply-template",
                          {"messages": [{"role": "user", "content": user_text}]})["prompt"]
