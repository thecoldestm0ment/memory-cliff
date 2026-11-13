"""Scoring rules: grade a model's free-text answer against the hidden needle.

These rules are pre-registered (copied verbatim into docs/preregistration.md
before any experiment) and must not change once experiments start. All
functions are pure: no I/O, no randomness.

Normalization (``normalize``)
    lowercase; repeatedly strip surrounding whitespace, straight/curly quotes
    (' " ‘ ’ “ ”) and periods from both ends; collapse every
    internal whitespace run to a single space.

Per scenario
    S1  correct iff normalize(output) contains normalize(answer). No value is
        extracted; ``char_match`` is None.
    S2, S4  extract the first run of exactly 7 digits that is not adjacent to
        another digit (an 8-digit run yields nothing). Correct iff it equals
        the answer.
    S3  extract the first run of exactly 32 hex chars (case-insensitive) not
        adjacent to another hex char; if none, the longest hex run of length
        >= 8 (first one on ties, same boundary rule). Compared lowercase.
    S3c correct iff normalize(output) contains normalize(answer). The
        "extracted" value is normalize(output) when it is non-empty and not a
        refusal.
    S6  extract the first IPv4 dotted quad (1-3 digits per octet) that is not
        preceded by a digit or "digit." and not followed by a digit or
        ".digit" (so an address inside a longer dotted string yields nothing;
        a sentence-final period is allowed).

char_match (only when a value was extracted; None otherwise and always for S1;
1.0 whenever the answer is correct)
    S2, S3, S4, S6: number of positions i < min(len(extracted), len(answer))
        where extracted[i] == answer[i] (case-insensitive), divided by
        len(answer). Extra or missing characters simply do not match.
    S3c: the same, word by word: positional matches between the words of the
        extracted value and the words of normalize(answer), divided by the
        number of answer words.

Failure shape
    correct -> "correct".
    value extracted -> "partial" if char_match >= 0.5, else "wrong_value".
    nothing extracted -> "refusal".
    S1 (no extraction): "refusal" if normalize(output) is empty or contains a
        REFUSAL_PATTERNS entry, else "wrong_value".
    S3c: no extracted value (empty or refusal pattern) -> "refusal".
    For S2/S3/S4/S6 refusal patterns are not consulted: a value is graded if
    present, otherwise the outcome is "refusal".

matched_distractor
    S4 only: True iff the answer is not correct and the extracted value equals
    one of the task's distractor values. False for every other scenario.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from memcliff.config import Scenario

Failure = Literal["correct", "partial", "wrong_value", "refusal"]

# Matched as substrings of the normalized output (case-insensitive).
# Empty output is also a refusal.
REFUSAL_PATTERNS: tuple[str, ...] = (
    "not mentioned",
    "does not mention",
    "doesn't mention",
    "no mention",
    "not provided",
    "no information",
    "not found",
    "cannot find",
    "can't find",
    "could not find",
    "unable to",
    "i don't know",
    "unknown",
    "not specified",
    "not stated",
)

PARTIAL_THRESHOLD = 0.5

_STRIP_CHARS = " \t\r\n\f\v'\"‘’“”."
_WS = re.compile(r"\s+")
_DIGITS7 = re.compile(r"(?<!\d)\d{7}(?!\d)")
_HEX32 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")
_HEX_RUN = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,}(?![0-9a-fA-F])")
_IPV4 = re.compile(r"(?<!\d)(?<!\d\.)\d{1,3}(?:\.\d{1,3}){3}(?!\d)(?!\.\d)")


@dataclass(frozen=True)
class Score:
    correct: bool
    failure: Failure
    extracted: str | None
    char_match: float | None
    matched_distractor: bool


def normalize(text: str) -> str:
    """Lowercase, strip surrounding whitespace/quotes/periods, collapse spaces."""
    return _WS.sub(" ", text.lower().strip(_STRIP_CHARS))


def is_refusal(normalized: str) -> bool:
    return not normalized or any(p in normalized for p in REFUSAL_PATTERNS)


def _positional(a: list[str] | str, answer: list[str] | str) -> float:
    if not answer:
        return 0.0
    return sum(x == y for x, y in zip(a, answer)) / len(answer)


def _extract_hex(output: str) -> str | None:
    m = _HEX32.search(output)
    if m:
        return m.group(0)
    best = None
    for m in _HEX_RUN.finditer(output):
        if best is None or len(m.group(0)) > len(best):
            best = m.group(0)
    return best


def _extract(scenario: Scenario, output: str) -> str | None:
    if scenario in (Scenario.S2, Scenario.S4):
        m = _DIGITS7.search(output)
        return m.group(0) if m else None
    if scenario is Scenario.S3:
        return _extract_hex(output)
    if scenario is Scenario.S6:
        m = _IPV4.search(output)
        return m.group(0) if m else None
    raise ValueError(f"no extractor for {scenario}")


def _shape(char_match: float) -> Failure:
    return "partial" if char_match >= PARTIAL_THRESHOLD else "wrong_value"


def score(scenario: Scenario, answer: str, output: str,
          distractors: tuple[str, ...] = ()) -> Score:
    scenario = Scenario(scenario)
    norm_out = normalize(output)
    norm_ans = normalize(answer)

    if scenario is Scenario.S1:
        if norm_ans in norm_out and norm_ans:
            return Score(True, "correct", None, None, False)
        failure: Failure = "refusal" if is_refusal(norm_out) else "wrong_value"
        return Score(False, failure, None, None, False)

    if scenario is Scenario.S3C:
        if norm_ans and norm_ans in norm_out:
            return Score(True, "correct", norm_out, 1.0, False)
        if is_refusal(norm_out):
            return Score(False, "refusal", None, None, False)
        cm = _positional(norm_out.split(" "), norm_ans.split(" "))
        return Score(False, _shape(cm), norm_out, cm, False)

    extracted = _extract(scenario, output)
    if extracted is None:
        return Score(False, "refusal", None, None, False)
    extracted = extracted.lower()
    ans = answer.strip().lower()
    if extracted == ans:
        return Score(True, "correct", extracted, 1.0, False)
    cm = _positional(extracted, ans)
    distractor = scenario is Scenario.S4 and extracted in {d.lower() for d in distractors}
    return Score(False, _shape(cm), extracted, cm, distractor)
