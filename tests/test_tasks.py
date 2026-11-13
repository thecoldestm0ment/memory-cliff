import math

import pytest

from conftest import WhitespaceTokenizer
from memcliff.config import Scenario
from memcliff.needles import make_needle
from memcliff.tasks import Task, build_tasks, make_prompt, read_tasks, write_tasks

SHORT = dict(lengths=(512, 1024), reps=2)


def test_same_slot_same_answer_across_lengths(essays, tok):
    ts = build_tasks("m", (Scenario.S3,), essays, tok, **SHORT)
    a = {t.answer for t in ts if t.depth_idx == 2 and t.rep == 1}
    assert len(a) == 1
    assert {t.length for t in ts if t.depth_idx == 2 and t.rep == 1} == {512, 1024}


def test_prompt_tokens_near_length(essays, tok):
    for t in build_tasks("m", (Scenario.S2,), essays, tok, **SHORT):
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))


def test_write_read_roundtrip(tmp_path, essays, tok):
    ts = build_tasks("m", (Scenario.S1,), essays, tok, **SHORT)[:3]
    h1 = write_tasks(ts, tmp_path / "t.jsonl"); h2 = write_tasks(ts, tmp_path / "u.jsonl")
    assert h1 == h2 and read_tasks(tmp_path / "t.jsonl") == ts
    back = read_tasks(tmp_path / "t.jsonl")[0]
    assert isinstance(back.scenario, Scenario) and isinstance(back.distractors, tuple)


def test_write_tasks_hash_is_sha256_of_file(tmp_path, essays, tok):
    import hashlib
    ts = build_tasks("m", (Scenario.S1,), essays, tok, lengths=(512,), reps=1)
    h = write_tasks(ts, tmp_path / "t.jsonl")
    assert h == hashlib.sha256((tmp_path / "t.jsonl").read_bytes()).hexdigest()


def test_task_key_answer_and_count(essays, tok):
    ts = build_tasks("mod", (Scenario.S1, Scenario.S2), essays, tok, **SHORT)
    assert len(ts) == 2 * 2 * 5 * 2
    assert len({t.key for t in ts}) == len(ts)
    t = next(t for t in ts if t.scenario is Scenario.S2 and t.length == 1024
             and t.depth_idx == 3 and t.rep == 1)
    assert t.key == "mod|S2|1024|3|1" and t.model_id == "mod"
    n = make_needle(Scenario.S2, 3, 1)
    assert t.answer == n.value and t.distractors == ()
    assert t.prompt.count(n.sentence) == 1
    assert t.prompt.endswith(f"\n\n{n.question} Answer with the exact value only.</user>")


def test_make_prompt(tok):
    assert make_prompt("DOC", "Q?", tok) == "<user>DOC\n\nQ? Answer with the exact value only.</user>"


def test_unsupported_scenarios_raise(essays, tok):
    for sc in (Scenario.S4, Scenario.S6):
        with pytest.raises(ValueError):
            build_tasks("m", (sc,), essays, tok, **SHORT)


class ChunkTokenizer(WhitespaceTokenizer):
    """Each word becomes ceil(len/3) tokens, so a 32-char hash has 11 tokens."""

    def tokenize(self, text):
        ids = []
        for word in text.split():
            for i in range(math.ceil(len(word) / 3)):
                ids.extend(super().tokenize(word[3 * i:3 * i + 3]))
        return ids


def test_s3c_phrase_matches_s3_hash_token_count(essays):
    tok = ChunkTokenizer()
    ts = build_tasks("m", (Scenario.S3, Scenario.S3C), essays, tok, lengths=(512,), reps=2)
    by = {(t.scenario, t.depth_idx, t.rep): t for t in ts}
    for d in range(5):
        for r in range(2):
            s3, s3c = by[(Scenario.S3, d, r)], by[(Scenario.S3C, d, r)]
            assert s3.answer == make_needle(Scenario.S3, d, r).value
            assert len(tok.tokenize(s3c.answer)) == len(tok.tokenize(s3.answer))
            assert abs(s3c.prompt_tokens - 512) <= 16


class CountingTokenizer(WhitespaceTokenizer):
    def __init__(self):
        super().__init__()
        self.long_calls = 0

    def tokenize(self, text):
        if len(text.split()) > 300:
            self.long_calls += 1
        return super().tokenize(text)


def test_full_document_tokenize_calls_bounded(essays):
    tok = CountingTokenizer()
    ts = build_tasks("m", (Scenario.S1, Scenario.S2), essays, tok, lengths=(512, 2048), reps=2)
    assert tok.long_calls <= 4 * len(ts)


def test_task_is_frozen():
    t = Task("k", "m", Scenario.S1, 512, 0, 0, "p", 5, "a")
    with pytest.raises(Exception):
        t.answer = "b"
