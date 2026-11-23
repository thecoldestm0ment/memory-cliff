"""Scoring rules: grade a model's free-text answer against the hidden needle.

These rules are pre-registered (copied verbatim into docs/preregistration.md
before any experiment) and must not change once experiments start. All
functions are pure: no I/O, no randomness.

Normalization
    ``normalize`` (S1): lowercase; repeatedly strip surrounding whitespace,
    straight/curly quotes (' " ‘ ’ “ ”) and periods from both
    ends; collapse every internal whitespace run to a single space.
    ``normalize_s3c`` (S3c, applied to both output and answer): lowercase;
    replace every character in S3C_PUNCT (punctuation, quotes and markdown
    characters, anywhere in the text) with a space; collapse whitespace runs
    to a single space; strip both ends.

Per scenario
    S1  correct iff normalize(output) contains normalize(answer). No value is
        extracted; ``char_match`` is None.
    S2, S4, S7  first, digit groups joined by single separators are collapsed:
        every maximal match of ``\\d{1,4}([, -]\\d{2,4})+`` that is not
        adjacent to another digit (each separator is exactly one ",", space
        or "-") and whose digits total 5-9 is replaced by its digits alone
        ("4,817,305" -> "4817305", "481-7305" -> "4817305").
        Then extract the first run of exactly 7 digits not adjacent to another
        digit; if none, the first run of 5-9 digits not adjacent to another
        digit. Correct iff the extracted value equals the answer.
    S3, S7h  extract the first run of exactly 32 hex chars (case-insensitive) not
        adjacent to another hex char; if none, the longest hex run of length
        >= 8 (first one on ties, same boundary rule). Compared lowercase.
        (S7h: post-hoc batch 4, added after the registered run.)
    S8  as S3 with 64 in place of 32: the first run of exactly 64 hex chars
        (case-insensitive) not adjacent to another hex char; if none, the longest
        hex run of length >= 8 (first one on ties). Compared lowercase. (Post-hoc
        batch 5, added after the registered run.)
    S3c correct iff normalize_s3c(output) contains normalize_s3c(answer) as a
        substring. Otherwise the output counts as "extracted" (extracted value
        = normalize_s3c(output)) iff at least one answer word that is not in
        STOPWORDS appears as a word of normalize_s3c(output). Refusal patterns
        are not consulted for S3c.
    S6  extract the first IPv4 dotted quad (1-3 digits per octet) that is not
        preceded by a digit or "digit." and not followed by a digit or
        ".digit" (so an address inside a longer dotted string yields nothing;
        a sentence-final period is allowed).

char_match (only when a value was extracted; None otherwise and always for S1;
1.0 whenever the answer is correct)
    S2, S3, S4, S6, S7, S7h, S8: max(0, 1 - levenshtein(extracted, answer) / len(answer)),
        case-insensitive; levenshtein = unit-cost insert/delete/substitute
        edit distance over characters.
    S3c: LCS(answer words, output words) / number of answer words, where LCS
        is the length of the longest common (not necessarily contiguous)
        subsequence of words after normalize_s3c.

Failure shape
    correct -> "correct".
    value extracted -> "partial" if char_match >= 0.5, else "wrong_value".
    nothing extracted -> "refusal".
    S1 (no extraction): "refusal" if normalize(output) is empty or contains a
        REFUSAL_PATTERNS entry, else "wrong_value".
    For S2/S3/S4/S6/S7/S7h/S8 refusal patterns are not consulted: a value is graded if
    present, otherwise the outcome is "refusal".

matched_distractor
    S4, S7, S7h and S8 (S7, S7h, S8: post-hoc, added after the registered run): True iff
    the answer is not correct and the extracted value equals one of the task's distractor
    values (compared lowercase). False for every other scenario.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from memcliff.config import Scenario

Failure = Literal["correct", "partial", "wrong_value", "refusal"]

# S1 only. Matched as substrings of the normalized output (case-insensitive).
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

# S3c: answer words that do not count as evidence of an attempted answer.
STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "of", "at", "in", "on", "by", "to", "from", "past",
    "above", "below", "under", "over", "near", "across", "through", "along",
    "beside", "beyond", "toward", "into",
})

# S3c: characters replaced by a space anywhere in the text.
S3C_PUNCT = "*`,;:!?()[]{}<>\"'‘’“”._#~|"

PARTIAL_THRESHOLD = 0.5

_STRIP_CHARS = " \t\r\n\f\v'\"‘’“”."
_WS = re.compile(r"\s+")
_S3C_PUNCT_TABLE = str.maketrans({c: " " for c in S3C_PUNCT})
_DIGIT_GROUPS = re.compile(r"(?<!\d)\d{1,4}(?:[, \-]\d{2,4})+(?!\d)")
_DIGITS7 = re.compile(r"(?<!\d)\d{7}(?!\d)")
_DIGITS5_9 = re.compile(r"(?<!\d)\d{5,9}(?!\d)")
_HEX32 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{32}(?![0-9a-fA-F])")
_HEX64 = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])")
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


def normalize_s3c(text: str) -> str:
    """Lowercase, blank out S3C_PUNCT anywhere, collapse and strip spaces."""
    return _WS.sub(" ", text.lower().translate(_S3C_PUNCT_TABLE)).strip()


def is_refusal(normalized: str) -> bool:
    return not normalized or any(p in normalized for p in REFUSAL_PATTERNS)


def levenshtein(a: str, b: str) -> int:
    """Unit-cost edit distance (insert, delete, substitute)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _collapse_digit_groups(text: str) -> str:
    def join(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return digits if 5 <= len(digits) <= 9 else m.group(0)
    return _DIGIT_GROUPS.sub(join, text)


def _extract_number(output: str) -> str | None:
    text = _collapse_digit_groups(output)
    m = _DIGITS7.search(text) or _DIGITS5_9.search(text)
    return m.group(0) if m else None


def _extract_hex(output: str, exact: re.Pattern[str] = _HEX32) -> str | None:
    """The first match of `exact` (a run of exactly 32, or 64, hex chars), else the longest
    hex run of >= 8 (the first on ties)."""
    m = exact.search(output)
    if m:
        return m.group(0)
    best = None
    for m in _HEX_RUN.finditer(output):
        if best is None or len(m.group(0)) > len(best):
            best = m.group(0)
    return best


def _extract(scenario: Scenario, output: str) -> str | None:
    if scenario in (Scenario.S2, Scenario.S4, Scenario.S7):
        return _extract_number(output)
    if scenario in (Scenario.S3, Scenario.S7H):
        return _extract_hex(output)
    if scenario is Scenario.S8:
        return _extract_hex(output, _HEX64)
    if scenario is Scenario.S6:
        m = _IPV4.search(output)
        return m.group(0) if m else None
    raise ValueError(f"no extractor for {scenario}")


def extract_value(scenario: Scenario | str, output: str) -> str | None:
    """The value score() grades, read from the output alone (no answer needed): S2, S4, S7
    number, S3, S7h and S8 hex, S6 IPv4 address, lowercased as score() compares them; None if
    there is none (score(): "refusal"). S3c: normalize_s3c(output), None if empty (score()
    counts it as extracted only when an answer word is in it, which needs the answer). S1:
    None (no value is extracted)."""
    scenario = Scenario(scenario)
    if scenario is Scenario.S1:
        return None
    if scenario is Scenario.S3C:
        return normalize_s3c(output) or None
    value = _extract(scenario, output)
    return None if value is None else value.lower()


def _shape(char_match: float) -> Failure:
    return "partial" if char_match >= PARTIAL_THRESHOLD else "wrong_value"


def _score_s3c(answer: str, output: str) -> Score:
    out = normalize_s3c(output)
    ans = normalize_s3c(answer)
    if ans and ans in out:
        return Score(True, "correct", out, 1.0, False)
    out_words = out.split()
    ans_words = ans.split()
    present = set(out_words)
    if not any(w in present for w in ans_words if w not in STOPWORDS):
        return Score(False, "refusal", None, None, False)
    cm = _lcs(ans_words, out_words) / len(ans_words)
    return Score(False, _shape(cm), out, cm, False)


def score(scenario: Scenario, answer: str, output: str,
          distractors: tuple[str, ...] = ()) -> Score:
    scenario = Scenario(scenario)

    if scenario is Scenario.S1:
        norm_out = normalize(output)
        norm_ans = normalize(answer)
        if norm_ans and norm_ans in norm_out:
            return Score(True, "correct", None, None, False)
        failure: Failure = "refusal" if is_refusal(norm_out) else "wrong_value"
        return Score(False, failure, None, None, False)

    if scenario is Scenario.S3C:
        return _score_s3c(answer, output)

    extracted = extract_value(scenario, output)
    if extracted is None:
        return Score(False, "refusal", None, None, False)
    ans = answer.strip().lower()
    if extracted == ans:
        return Score(True, "correct", extracted, 1.0, False)
    cm = max(0.0, 1 - levenshtein(extracted, ans) / len(ans))
    distractor = (scenario in (Scenario.S4, Scenario.S7, Scenario.S7H, Scenario.S8)
                  and extracted in {d.lower() for d in distractors})
    return Score(False, _shape(cm), extracted, cm, distractor)
