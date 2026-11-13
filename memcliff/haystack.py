"""Long "haystack" documents: essay filler with one needle sentence at a depth.

Token budgets are reached without repeatedly tokenizing whole documents: the
corpus is split into sentences once, each sentence's token count is memoized,
sentences are assembled by those cached counts (the last one cut at a word
boundary to close the gap), and the assembled text is then measured with at
most `_MAX_MEASURES` full tokenize calls, re-targeting after each.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from memcliff.tokenizer import Tokenizer

_PARAGRAPH = re.compile(r"\n\s*\n")
# whitespace after ., ! or ? (optionally followed by a closing quote/bracket)
_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")
_MAX_MEASURES = 3   # full-document tokenize calls per document
_CLOSE_ENOUGH = 2   # stop re-targeting once within this many tokens

Unit = tuple[str, str]  # (sentence text, separator that follows it)


def load_corpus(essay_dir: Path) -> list[str]:
    """Texts of `essay_dir/*.txt`, sorted by file name."""
    return [p.read_text(encoding="utf-8") for p in sorted(Path(essay_dir).glob("*.txt"))]


def split_sentences(text: str) -> list[Unit]:
    """Sentences of `text` with whitespace normalised; paragraph ends keep '\\n\\n'."""
    units: list[Unit] = []
    for para in _PARAGRAPH.split(text.strip()):
        sents = [" ".join(s.split()) for s in _SENTENCE_GAP.split(para)]
        sents = [s for s in sents if s]
        units += [(s, " ") for s in sents[:-1]]
        if sents:
            units.append((sents[-1], "\n\n"))
    return units


class Haystack:
    """Essay corpus prepared once for building many documents with one tokenizer."""

    def __init__(self, essays: list[str], tok: Tokenizer) -> None:
        self.tok = tok
        self.essays = [split_sentences(e) for e in essays]
        if not any(self.essays):
            raise ValueError("essay corpus contains no sentences")
        self._counts: dict[str, int] = {}

    def count(self, text: str) -> int:
        n = self._counts.get(text)
        if n is None:
            n = self._counts[text] = len(self.tok.tokenize(text))
        return n

    def _fragment(self, text: str, n_tokens: int, gap: int) -> str | None:
        """A word-prefix of `text` estimated at about `gap` tokens, ended with '.'."""
        words = text.split()
        k = min(round(gap * len(words) / n_tokens), len(words) - 1)
        if k <= 0:
            return None
        return " ".join(words[:k]).rstrip(",;:-") + "."

    def filler(self, rep: int, n_tokens: int) -> tuple[list[Unit], list[int]]:
        """Sentences from essay `rep` onward (cycling) totalling about `n_tokens`."""
        units: list[Unit] = []
        counts: list[int] = []
        total = 0
        i = rep
        while total < n_tokens:
            for text, sep in self.essays[i % len(self.essays)]:
                c = self.count(text)
                if total + c > n_tokens:
                    frag = self._fragment(text, c, n_tokens - total)
                    if frag is not None:
                        units.append((frag, sep))
                        counts.append(self.count(frag))
                    return units, counts
                units.append((text, sep))
                counts.append(c)
                total += c
            i += 1
        return units, counts

    @staticmethod
    def render(needle_sentence: str, units: list[Unit], counts: list[int],
               depth: float) -> str:
        """Insert the needle at the sentence boundary nearest `depth` of the filler."""
        goal = depth * sum(counts)
        best_k, best_err, cum = 0, abs(goal), 0
        for k, c in enumerate(counts, start=1):
            cum += c
            if abs(cum - goal) < best_err:
                best_k, best_err = k, abs(cum - goal)
        doc = units[:best_k] + [(needle_sentence, " ")] + units[best_k:]
        return "".join(t + s for t, s in doc).rstrip()

    def build(self, needle_sentence: str, target: int, depth: float, rep: int,
              wrap: Callable[[str], str] = lambda d: d) -> tuple[str, int]:
        """Document whose wrapped form `wrap(doc)` has about `target` tokens.

        Returns (wrap(doc), its token count)."""
        overhead = len(self.tok.tokenize(wrap(""))) + self.count(needle_sentence)
        filler_target = target - overhead
        for _ in range(_MAX_MEASURES):
            units, counts = self.filler(rep, max(filler_target, 0))
            out = wrap(self.render(needle_sentence, units, counts, depth))
            n = len(self.tok.tokenize(out))
            if abs(target - n) <= _CLOSE_ENOUGH:
                break
            filler_target += target - n
        return out, n


def build_document(essays: list[str], needle_sentence: str, body_tokens: int,
                   depth: float, rep: int, tok: Tokenizer) -> str:
    """Essays from index `rep` (cycling) filling `body_tokens`, with the needle
    sentence at the sentence boundary nearest relative position `depth`."""
    return Haystack(essays, tok).build(needle_sentence, body_tokens, depth, rep)[0]
