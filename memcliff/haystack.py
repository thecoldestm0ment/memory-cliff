"""Long "haystack" documents: filler text with a needle at a depth.

The filler is a sequence of text units: essay sentences (`Haystack(essays, tok)`)
or log lines (`Haystack.from_lines(lines, tok)`). Besides the needle, further
sentences can be inserted at their own depths (S4 look-alike distractors).

Token budgets are reached without repeatedly tokenizing whole documents: the
corpus is split into units once, each unit's token count is memoized, units are
assembled by those cached counts (the last one cut at a word boundary to close
the gap), and the assembled text is then measured with at most `_MAX_MEASURES`
full tokenize calls, re-targeting after each.
"""
from __future__ import annotations

import re
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path
from typing import Callable, Sequence

from memcliff.config import DEPTHS, REPS
from memcliff.tokenizer import Tokenizer

_PARAGRAPH = re.compile(r"\n\s*\n")
# whitespace after ., ! or ? (optionally followed by a closing quote/bracket)
_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")
_MAX_MEASURES = 3   # full-document tokenize calls per document
_CLOSE_ENOUGH = 2   # stop re-targeting once within this many tokens

# syslog line prefix "Mon DD HH:MM:SS host "
_SYSLOG_PREFIX = re.compile(r"^\w{3}\s+\d+ \d\d:\d\d:\d\d \S+ ")

Unit = tuple[str, str]      # (unit text, separator that follows it)
Insert = tuple[str, float]  # (sentence, relative depth) inserted besides the needle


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


def slot_start(depth_idx: int, rep: int, n_sources: int) -> int:
    """First source (essay, or log line) of the documents of slot (depth_idx, rep):
    (slot * n_sources) // (len(DEPTHS) * REPS) with slot = depth_idx * REPS + rep (the
    product first, then the floor division). The 25 slots start at places spread over the
    whole corpus (all different when n_sources >= 25), and a slot starts at the same place
    at every length ("same board")."""
    return (depth_idx * REPS + rep) * n_sources // (len(DEPTHS) * REPS)


def _boundary(cum: list[int], goal: float) -> int:
    """Index k minimising |cum[k] - goal| (earliest on ties); `cum` is increasing."""
    i = bisect_left(cum, goal)
    if i == len(cum):
        return i - 1
    if i > 0 and goal - cum[i - 1] <= cum[i] - goal:
        return i - 1
    return i


class Haystack:
    """Filler corpus prepared once for building many documents with one tokenizer.

    `sources` are lists of units; the filler from `start` reads sources from index
    `start` onward, cycling (build_tasks passes `slot_start(depth_idx, rep, len(sources))`)."""

    needle_sep = " "      # separator written after each inserted sentence
    fragment_end = "."    # appended to the word-prefix that closes the budget
    # if set, an inserted sentence borrows this prefix from a neighbouring unit
    line_prefix: re.Pattern[str] | None = None

    def __init__(self, essays: list[str], tok: Tokenizer) -> None:
        self._setup([split_sentences(e) for e in essays], tok)

    @classmethod
    def from_lines(cls, lines: list[str], tok: Tokenizer) -> Haystack:
        """Line-based filler (logs): one source per non-blank line, in order, so the
        filler from `start` starts at non-blank line `start`; every line and the needle
        end in '\\n'."""
        hay = cls.__new__(cls)
        hay._setup([[(ln.rstrip(), "\n")] for ln in lines if ln.strip()], tok)
        hay.needle_sep = "\n"
        hay.fragment_end = ""
        hay.line_prefix = _SYSLOG_PREFIX  # inserted lines borrow a neighbour's prefix
        return hay

    def _setup(self, sources: list[list[Unit]], tok: Tokenizer) -> None:
        self.tok = tok
        self.sources = sources
        if not any(self.sources):
            raise ValueError("filler corpus contains no text units")
        self._counts: dict[str, int] = {}

    def count(self, text: str) -> int:
        n = self._counts.get(text)
        if n is None:
            n = self._counts[text] = len(self.tok.tokenize(text))
        return n

    def _fragment(self, text: str, n_tokens: int, gap: int) -> str | None:
        """A word-prefix of `text` estimated at about `gap` tokens, ended with
        `fragment_end`."""
        words = text.split()
        k = min(round(gap * len(words) / n_tokens), len(words) - 1)
        if k <= 0:
            return None
        return " ".join(words[:k]).rstrip(",;:-") + self.fragment_end

    def filler(self, start: int, n_tokens: int) -> tuple[list[Unit], list[int]]:
        """Units from source `start` onward (cycling) totalling about `n_tokens`."""
        units: list[Unit] = []
        counts: list[int] = []
        total = 0
        i = start
        while total < n_tokens:
            for text, sep in self.sources[i % len(self.sources)]:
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

    def render(self, needle_sentence: str, units: list[Unit], counts: list[int],
               depth: float, extra: Sequence[Insert] = ()) -> str:
        """Insert the needle (and each `extra` sentence) at the unit boundary nearest
        its depth of the filler; sentences sharing a boundary go in depth order."""
        cum = [0, *accumulate(counts)]
        inserts = sorted([(depth, needle_sentence), *((d, s) for s, d in extra)],
                         key=lambda x: x[0])
        at: dict[int, list[str]] = {}
        for d, sent in inserts:
            at.setdefault(_boundary(cum, d * cum[-1]), []).append(sent)
        doc: list[Unit] = []
        for k in range(len(units) + 1):
            doc += [(self._decorate(sent, units, k), self.needle_sep)
                    for sent in at.get(k, ())]
            if k < len(units):
                doc.append(units[k])
        return "".join(t + s for t, s in doc).rstrip()

    def _decorate(self, sent: str, units: list[Unit], k: int) -> str:
        """`sent` inserted at boundary k, with `line_prefix` copied from the line
        before it (else after it, then one further out on each side); bare if
        none of those has the prefix (e.g. a cut-off last line)."""
        if self.line_prefix is None:
            return sent
        for j in (k - 1, k, k - 2, k + 1):
            if 0 <= j < len(units):
                m = self.line_prefix.match(units[j][0])
                if m:
                    return m.group(0) + sent
        return sent

    def build(self, needle_sentence: str, target: int, depth: float, start: int,
              wrap: Callable[[str], str] = lambda d: d,
              extra: Sequence[Insert] = ()) -> tuple[str, int]:
        """Document whose wrapped form `wrap(doc)` has about `target` tokens, filler from
        source `start`, with the needle at `depth` and each `extra` (sentence, depth) at
        its depth.

        Returns (wrap(doc), its token count)."""
        overhead = (len(self.tok.tokenize(wrap(""))) + self.count(needle_sentence)
                    + sum(self.count(s) for s, _ in extra))
        filler_target = target - overhead
        for _ in range(_MAX_MEASURES):
            units, counts = self.filler(start, max(filler_target, 0))
            out = wrap(self.render(needle_sentence, units, counts, depth, extra))
            n = len(self.tok.tokenize(out))
            if abs(target - n) <= _CLOSE_ENOUGH:
                break
            filler_target += target - n
        return out, n


def build_document(essays: list[str], needle_sentence: str, body_tokens: int,
                   depth: float, start: int, tok: Tokenizer) -> str:
    """Essays from index `start` (cycling) filling `body_tokens`, with the needle
    sentence at the sentence boundary nearest relative position `depth`."""
    return Haystack(essays, tok).build(needle_sentence, body_tokens, depth, start)[0]
