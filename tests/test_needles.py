import re

import pytest

from conftest import WhitespaceTokenizer
from memcliff.config import REPLICATION_SEED, Scenario
from memcliff.needles import _S2_AREAS, _S2_ROOMS, Needle, make_needle, make_phrase_needle

SLOTS = [(d, r) for d in range(5) for r in range(5)]


def test_same_inputs_same_needle():
    assert make_needle(Scenario.S3, 2, 4) == make_needle(Scenario.S3, 2, 4)


def test_formats():
    assert re.fullmatch(r"[0-9a-f]{32}", make_needle(Scenario.S3, 0, 0).value)
    assert re.fullmatch(r"[1-9][0-9]{6}", make_needle(Scenario.S2, 0, 0).value)
    n = make_needle(Scenario.S1, 1, 1); assert n.value in n.sentence and n.key in n.question


def test_values_differ_across_slots():
    vals = {make_needle(Scenario.S3, d, r).value for d in range(5) for r in range(5)}
    assert len(vals) == 25


def test_phrase_matches_target_tokens():
    tok = WhitespaceTokenizer()   # tests/conftest.py: 공백 기준 가짜 토크나이저
    n = make_phrase_needle(9, tok, 0, 0)
    assert len(tok.tokenize(n.value)) == 9 and n.value in n.sentence


# --- additional checks ---

def test_exact_sentence_and_question_formats():
    n = make_needle(Scenario.S1, 0, 0)
    assert n.sentence == f"The secret ingredient in {n.key} is {n.value}."
    assert n.question == f"What is the secret ingredient in {n.key}?"
    assert 2 <= len(n.value.split()) <= 3
    n = make_needle(Scenario.S2, 0, 0)
    assert n.sentence == f"The access code for the {n.key} is {n.value}."
    assert n.question == f"What is the access code for the {n.key}?"
    n = make_needle(Scenario.S3, 0, 0)
    assert n.sentence == f"The checksum of {n.key} is {n.value}."
    assert n.question == f"What is the checksum of {n.key}?"
    n = make_phrase_needle(9, WhitespaceTokenizer(), 0, 0)
    assert n.scenario is Scenario.S3C
    assert n.key.startswith("the ")
    club = n.key[len("the "):]
    assert n.sentence == f'The motto of the {club} is "{n.value}".'
    assert n.question == f"What is the motto of the {club}?"


def test_needle_is_frozen():
    n = make_needle(Scenario.S2, 0, 0)
    with pytest.raises(Exception):
        n.value = "x"  # type: ignore[misc]
    assert isinstance(n, Needle)


@pytest.mark.parametrize("scenario", [Scenario.S3C, Scenario.S4, Scenario.S6])
def test_make_needle_rejects_other_scenarios(scenario):
    with pytest.raises(ValueError):
        make_needle(scenario, 0, 0)


def test_seed_changes_needles():
    assert make_needle(Scenario.S3, 0, 0, seed=1) != make_needle(Scenario.S3, 0, 0, seed=2)


@pytest.mark.parametrize("scenario", [Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S7,
                                      Scenario.S7H])
def test_values_and_keys_distinct_and_no_leaks(scenario):
    needles = [make_needle(scenario, d, r) for d, r in SLOTS]
    assert len({n.value for n in needles}) == 25
    assert len({n.key for n in needles}) == 25
    for n in needles:
        assert n.value in n.sentence and n.key in n.question
        assert n.value not in n.question
        for other in needles:
            if other is not n:
                assert n.value not in other.sentence
                assert n.value not in other.question


def _words(phrases):
    return {w.lower() for p in phrases for w in p.split()}


def test_s1_pools_disjoint():
    from memcliff import needles as m
    owners = _words(m._S1_OWNERS)
    dishes = _words(m._S1_DISHES)
    ingredients = _words(m._S1_INGREDIENTS)
    assert not owners & dishes
    assert not owners & ingredients
    assert not dishes & ingredients
    # no near-miss either: a subject word must not be a prefix of an answer word
    # (e.g. "crumble" / "crumbled")
    for s in owners | dishes:
        assert not any(i.startswith(s) or s.startswith(i) for i in ingredients), s


def test_s3c_club_words_disjoint_from_motto_vocabulary():
    from memcliff import needles as m
    club = _words(m._S3C_TOWNS) | _words(m._S3C_ACTIVITIES) | {"club"}
    motto = _words(m._ADJECTIVES + m._NOUNS + m._VERBS + m._PREPOSITIONS
                   + m._ADVERBS + m._TIMES)
    assert not club & motto


@pytest.mark.parametrize("seed", range(0, 300, 7))
def test_s1_no_leak_across_seeds(seed):
    for d, r in SLOTS:
        n = make_needle(Scenario.S1, d, r, seed=seed)
        assert not _words([n.key.replace("'s", "")]) & _words([n.value])


def test_s1_answer_words_not_in_subject():
    for d, r in SLOTS:
        n = make_needle(Scenario.S1, d, r)
        key_words = set(n.key.lower().replace("'s", "").split())
        assert not key_words & set(n.value.lower().split())


@pytest.mark.parametrize("target", range(4, 26))
def test_phrase_all_targets(target):
    tok = WhitespaceTokenizer()
    for d, r in SLOTS[:5]:
        n = make_phrase_needle(target, tok, d, r)
        assert len(tok.tokenize(n.value)) == target


def test_phrase_needles_deterministic_and_distinct():
    tok = WhitespaceTokenizer()
    needles = [make_phrase_needle(12, tok, d, r) for d, r in SLOTS]
    assert needles == [make_phrase_needle(12, WhitespaceTokenizer(), d, r) for d, r in SLOTS]
    assert len({n.value for n in needles}) == 25
    assert len({n.key for n in needles}) == 25
    for n in needles:
        assert n.value not in n.question
        assert not set(n.value.split()) & set(n.key.lower().split()) - {"the"}


class CharChunkTokenizer(WhitespaceTokenizer):
    """Fake subword tokenizer: each word splits into ceil(len/4) tokens."""

    def tokenize(self, text):
        ids = []
        for w in text.split():
            for i in range(0, len(w), 4):
                ids.extend(super().tokenize(w[i:i + 4]))
        return ids


@pytest.mark.parametrize("target", [8, 13, 17, 21, 25])
def test_phrase_with_subword_tokenizer(target):
    tok = CharChunkTokenizer()
    for d, r in SLOTS[::5]:
        n = make_phrase_needle(target, tok, d, r)
        assert len(tok.tokenize(n.value)) == target


def test_phrase_impossible_target_raises():
    with pytest.raises(ValueError):
        make_phrase_needle(1, WhitespaceTokenizer(), 0, 0)


# ---------------------------------------------------------------- S7 target
@pytest.mark.parametrize("seed", [None, REPLICATION_SEED])
def test_s7_target_has_the_s2_format_and_its_own_values(seed):
    # S7's target is an S2 needle drawn under Scenario.S7: same sentence, question, key pool
    # and 7-digit values, but another value than the S2 needle of the same slot
    kw = {} if seed is None else {"seed": seed}
    places = {f"{a} {r}" for a in _S2_AREAS for r in _S2_ROOMS}
    for d, r in SLOTS:
        n, s2 = make_needle(Scenario.S7, d, r, **kw), make_needle(Scenario.S2, d, r, **kw)
        assert n.scenario is Scenario.S7 and n.key in places
        assert re.fullmatch(r"[1-9][0-9]{6}", n.value)
        assert n.sentence == f"The access code for the {n.key} is {n.value}."
        assert n.question == f"What is the access code for the {n.key}?"
        assert n.value != s2.value
        assert make_needle(Scenario.S7, d, r, **kw) == n


# ---------------------------------------------------------------- S7h target
@pytest.mark.parametrize("seed", [None, REPLICATION_SEED])
def test_s7h_target_is_the_s7_target_with_a_hash_value(seed):
    # S7h (post-hoc batch 4): the S7 target of the slot (same key, sentence and question
    # format) with a lowercase 32-hex value drawn under Scenario.S7h
    kw = {} if seed is None else {"seed": seed}
    for d, r in SLOTS:
        n, s7 = make_needle(Scenario.S7H, d, r, **kw), make_needle(Scenario.S7, d, r, **kw)
        assert n.scenario is Scenario.S7H and n.key == s7.key
        assert re.fullmatch(r"[0-9a-f]{32}", n.value)
        assert n.sentence == f"The access code for the {n.key} is {n.value}."
        assert n.question == s7.question == f"What is the access code for the {n.key}?"
        assert n.value != make_needle(Scenario.S3, d, r, **kw).value
        assert make_needle(Scenario.S7H, d, r, **kw) == n
    assert Scenario.S7H.value == "S7h"
