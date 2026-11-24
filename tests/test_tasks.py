import hashlib
import math
import re

import pytest

from conftest import SYSMON_TINY, CharTokenizer, WhitespaceTokenizer, synthetic_sysmon_csv
from memcliff.config import (
    DEPTHS, LENGTHS, REPLICATION_DOC_SHIFT, REPLICATION_SEED, REPLICATION_SETS, REPS, SEED,
    Scenario,
)
from memcliff.haystack import Haystack, slot_start
from memcliff.needles import make_needle
from memcliff.sysmon import make_s8_needle, parse_sysmon, s8_slot_target
from memcliff.special_docs import make_log_needle, scan_log
from memcliff.tasks import (
    PROMPT_TOLERANCE, Task, _body_builder, _fit_prompt, _refit_log_prompt, _to_json,
    build_tasks, make_prompt, read_tasks, task_key, write_tasks,
)

SHORT = dict(lengths=(512, 1024), reps=2)


def test_same_slot_same_answer_across_lengths(essays, tok):
    ts = build_tasks("m", (Scenario.S3,), essays, tok, **SHORT)
    a = {t.answer for t in ts if t.depth_idx == 2 and t.rep == 1}
    assert len(a) == 1
    assert {t.length for t in ts if t.depth_idx == 2 and t.rep == 1} == {512, 1024}


def test_same_slot_same_start_across_lengths(tok):
    # 49 numbered essays: a slot (depth_idx, rep) reads the same essays at every length
    # ("same board"), and different slots start at different essays
    essays = [f"Essay {i} opens here. " + "It has a few ordinary words in it. " * 20
              for i in range(49)]
    ts = build_tasks("m", (Scenario.S1,), essays, tok, lengths=(2048, 8192), reps=3)
    by = {(t.length, t.depth_idx, t.rep): t for t in ts}
    assert slot_start(1, 2, 49) == 13
    for n in (2048, 8192):
        assert by[(n, 1, 2)].prompt.startswith("<user>Essay 13 opens here.")
    assert by[(2048, 1, 2)].prompt[:400] == by[(8192, 1, 2)].prompt[:400]
    # (0, 2) is slot 2: the needle (depth 0) first, then essay 3
    needle = make_needle(Scenario.S1, 0, 2)
    for n in (2048, 8192):
        assert by[(n, 0, 2)].prompt.startswith(f"<user>{needle.sentence} Essay 3 opens here.")
    first = {(d, r): int(re.search(r"Essay (\d+) opens here", by[(2048, d, r)].prompt).group(1))
             for d in range(5) for r in range(3)}
    assert first == {(d, r): slot_start(d, r, 49) for d in range(5) for r in range(3)}
    assert len(set(first.values())) == 15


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


def test_s6_without_log_lines_raises(essays, tok):
    with pytest.raises(ValueError):
        build_tasks("m", (Scenario.S6,), essays, tok, **SHORT)


def test_s7h_body_builder_without_s7_target_raises(essays, tok):
    # build_tasks always passes the slot's S7 target; another caller gets a clear error
    hay = Haystack(essays, tok)
    needle = make_needle(Scenario.S7H, 0, 0)
    with pytest.raises(ValueError, match="s7_target"):
        _body_builder(Scenario.S7H, needle, 0.0, 0, tok, essays, hay, None, None)
    build = _body_builder(Scenario.S7H, needle, 0.0, 0, tok, essays, hay, None, None,
                          s7_target=make_needle(Scenario.S7, 0, 0))
    assert needle.sentence in build(400)[0]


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


# ---------------------------------------------------------------- replication task set
# the replication task set (docs/posthoc_plan.md): seed 20261209, doc_shift 1
REP2_SEED, REP2_SHIFT = REPLICATION_SEED, REPLICATION_DOC_SHIFT


# the scenarios that existed when the sha256 below was pinned (Task 25); S7 came later
PINNED_SCENARIOS = (Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C, Scenario.S4,
                    Scenario.S6)


def _all_scenario_bytes(essays, log_lines, scenarios=PINNED_SCENARIOS, **kw) -> bytes:
    ts = build_tasks("m", scenarios, essays, ChunkTokenizer(), lengths=(512, 1024),
                     reps=5, log_lines=log_lines, **kw)
    return "".join(_to_json(t) + "\n" for t in ts).encode("utf-8")


def test_default_tasks_bytes_pinned(essays, log_lines):
    # sha256 computed with the code before --seed/--doc-shift existed (Task 25): the default
    # build must stay byte-identical, so the task files on the server keep their sha256
    data = _all_scenario_bytes(essays, log_lines)
    assert hashlib.sha256(data).hexdigest() == (
        "31b300bfb54d6cd980cf91ae83b7e0666845f9e1b0ac3f335a9029168b646f06")
    assert _all_scenario_bytes(essays, log_lines, seed=SEED, doc_shift=0) == data


def test_s7_and_replication_bytes_pinned(essays, log_lines):
    # sha256 computed with the code before S7h existed (Task 35, commit 68dc6c2): S7 of the
    # default task set, and S1 and S7 of the three replication task sets (config.REPLICATION_SETS),
    # stay byte-identical, so the task files in use keep their sha256
    s7 = _all_scenario_bytes(essays, log_lines, scenarios=(Scenario.S7,))
    assert hashlib.sha256(s7).hexdigest() == (
        "b9cc30521d852f16f1d15bbd6c175e73cab08afe11443be469e7d12a0a6325c4")
    sets = b"".join(_all_scenario_bytes(essays, log_lines, scenarios=(Scenario.S1, Scenario.S7),
                                        seed=seed, doc_shift=shift)
                    for _, seed, shift in REPLICATION_SETS.values())
    assert hashlib.sha256(sets).hexdigest() == (
        "a304e9dd41cd8666c5c3010148893bb712b39fad4032e5e472e1346e3dfe12fa")


def test_post_hoc_scenarios_leave_the_other_scenarios_unchanged(essays, log_lines):
    # S7, S7h and S8 (post-hoc) add tasks of their own: built together with every other
    # scenario, the S1-S6 tasks are still the pinned bytes, then the S7 tasks (pinned above),
    # and the S7h, then the S8 tasks come last
    assert tuple(Scenario)[:len(PINNED_SCENARIOS)] == PINNED_SCENARIOS
    assert tuple(Scenario)[len(PINNED_SCENARIOS):] == (Scenario.S7, Scenario.S7H, Scenario.S8)
    every = _all_scenario_bytes(essays, log_lines, scenarios=tuple(Scenario),
                                sysmon=parse_sysmon(synthetic_sysmon_csv(200)))
    pinned = _all_scenario_bytes(essays, log_lines)
    s7 = _all_scenario_bytes(essays, log_lines, scenarios=(Scenario.S7,))
    assert every.startswith(pinned + s7)
    rest = every[len(pinned) + len(s7):].decode("utf-8").splitlines()
    assert len(rest) == 2 * 2 * 25
    assert all('"scenario": "S7h"' in line for line in rest[:50])
    assert all('"scenario": "S8"' in line for line in rest[50:])


# ---------------------------------------------------------------- S8 (post-hoc batch 5)
def _document(prompt: str) -> str:
    """The document of a prompt made by make_prompt with the test tokenizers' template."""
    return prompt[len("<user>"):prompt.rindex("\n\n")]


def test_s8_without_sysmon_raises(essays, tok):
    with pytest.raises(ValueError, match="S8 tasks need sysmon"):
        build_tasks("m", (Scenario.S8,), essays, tok, **SHORT)


def test_s8_tasks(essays, tok):
    log = parse_sysmon(SYSMON_TINY.read_text(encoding="utf-8"))
    kw = dict(lengths=(96, 160), sysmon=log)
    ts = build_tasks("m", (Scenario.S8,), essays, tok, **kw)
    assert len(ts) == 2 * 25 and len({t.key for t in ts}) == len(ts)
    for t in ts:
        target = s8_slot_target(log, t.depth_idx, t.rep)
        needle = make_s8_needle(log, t.depth_idx, t.rep)
        assert t.key == f"m|S8|{t.length}|{t.depth_idx}|{t.rep}" and t.scenario is Scenario.S8
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))
        assert t.answer == target.sha256 and re.fullmatch(r"[0-9a-f]{64}", t.answer)
        assert t.prompt.count(needle.sentence) == 1
        assert t.prompt.endswith(f"\n\n{needle.question} Answer with the exact value only.</user>")
        # distractors: the document's other SHA256 values, lowercase, in order, once each
        values = re.findall(r"SHA256=([0-9A-Fa-f]{64})(?![0-9A-Fa-f])", _document(t.prompt))
        assert t.distractors == tuple(dict.fromkeys(v.lower() for v in values
                                                    if v.lower() != t.answer))
    assert {t.answer for t in ts} == {c.sha256 for c in log.candidates}
    # deterministic; S8 uses neither the seed nor doc_shift
    assert build_tasks("m", (Scenario.S8,), essays, tok, **kw) == ts
    assert build_tasks("m", (Scenario.S8,), essays, tok, seed=REP2_SEED, doc_shift=3, **kw) == ts


def test_s8_tasks_at_every_length(essays):
    # 8 lengths x 25 slots = 200 tasks per model, on a synthetic log long enough for 129,024
    # tokens on one side of the answer line (CharTokenizer: about 3 characters per token)
    log = parse_sysmon(synthetic_sysmon_csv(1600))
    ts = build_tasks("m", (Scenario.S8,), essays, CharTokenizer(), sysmon=log)
    assert len(ts) == len(LENGTHS) * 25 == 200
    by = {(t.length, t.depth_idx, t.rep): t for t in ts}
    assert set(by) == {(n, d, r) for n in LENGTHS for d in range(5) for r in range(5)}
    for t in ts:
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.answer == by[2048, t.depth_idx, t.rep].answer      # same answer at every length
    # a slot's longer documents hold its shorter document's whole lines, in one block
    for d, r in ((1, 3), (2, 1), (3, 0)):
        docs = [_document(by[n, d, r].prompt) for n in LENGTHS]
        for short, longer in zip(docs, docs[1:]):
            assert "\n".join(short.split("\n")[1:-1]) in longer


def test_seed_changes_every_needle(essays, tok):
    scs = (Scenario.S1, Scenario.S2, Scenario.S3)
    base = build_tasks("m", scs, essays, tok, lengths=(512,), reps=5)
    other = build_tasks("m", scs, essays, tok, lengths=(512,), reps=5, seed=REP2_SEED)
    assert [t.key for t in base] == [t.key for t in other]
    assert {t.rep for t in other} == set(range(5))
    for sc in scs:
        cells = [(d, r) for d in range(5) for r in range(5)]
        a = {c: make_needle(sc, *c) for c in cells}
        b = {c: make_needle(sc, *c, seed=REP2_SEED) for c in cells}
        for t in (t for t in other if t.scenario is sc):
            n = b[t.depth_idx, t.rep]
            assert t.answer == n.value and n.sentence in t.prompt
            assert a[t.depth_idx, t.rep].sentence not in t.prompt
        assert all(a[c].sentence != b[c].sentence for c in cells)
        # values differ in every cell but one: S1 slot (2, 4) draws the same ingredient
        # under both seeds (its dish and owner differ, so the sentence does)
        same_value = [c for c in cells if a[c].value == b[c].value]
        assert same_value == ([(2, 4)] if sc is Scenario.S1 else [])
        if sc is Scenario.S1:
            # ... and so do its key and its question: the task asks about another dish
            assert a[2, 4].key != b[2, 4].key and a[2, 4].question != b[2, 4].question
            other_task = next(t for t in other if t.scenario is sc and (t.depth_idx, t.rep)
                              == (2, 4))
            assert b[2, 4].question in other_task.prompt
            assert a[2, 4].question not in other_task.prompt
        assert {n.key for n in a.values()} != {n.key for n in b.values()}


def test_seed_changes_the_s3c_and_s6_needles(essays, log_lines):
    # the replication seed also reaches the phrase (S3c) and log (S6) needle makers: the
    # answer differs from the default seed's in every one of the 25 cells
    tok = ChunkTokenizer()       # S3c needs a hash of several tokens (as in the S3c test)
    kw = dict(lengths=(512,), reps=5, log_lines=log_lines)
    scs = (Scenario.S3C, Scenario.S6)
    base = build_tasks("m", scs, essays, tok, **kw)
    other = build_tasks("m", scs, essays, tok, seed=REP2_SEED, **kw)
    assert [t.key for t in base] == [t.key for t in other]
    for sc in scs:
        a = {(t.depth_idx, t.rep): t for t in base if t.scenario is sc}
        b = {(t.depth_idx, t.rep): t for t in other if t.scenario is sc}
        assert len(a) == len(b) == 25
        assert [c for c in a if a[c].answer == b[c].answer] == [], sc
        assert all(a[c].answer not in b[c].prompt for c in a), sc


def test_doc_shift_moves_every_essay_start(tok, log_lines):
    essays = [f"Essay {i} opens here. " + "It has a few ordinary words in it. " * 20
              for i in range(49)]

    def starts(**kw):
        ts = build_tasks("m", (Scenario.S1,), essays, tok, lengths=(2048,), reps=5, **kw)
        return {(t.depth_idx, t.rep): int(re.search(r"Essay (\d+) opens here",
                                                     t.prompt).group(1)) for t in ts}

    base, shifted = starts(), starts(doc_shift=REP2_SHIFT)
    assert len(base) == 25
    assert all(shifted[c] == (base[c] + 1) % 49 != base[c] for c in base)
    # S6 log documents do not move
    s6 = dict(lengths=(512,), reps=2, log_lines=log_lines)
    assert ([t.prompt for t in build_tasks("m", (Scenario.S6,), essays, tok, **s6)]
            == [t.prompt for t in build_tasks("m", (Scenario.S6,), essays, tok, doc_shift=3,
                                              **s6)])



# ------------------------------------------------- S6 refit (docs/posthoc_plan.md, 5차 실험)
class DigitTokenizer(CharTokenizer):
    """Every digit costs a token, every other run of characters one token per 4 (rounded up):
    the 24-digit word ending each line of _digit_heavy_log is far denser than the rest, so a
    cut of the line by its word count jumps by tens of tokens."""

    def tokenize(self, text):
        light = re.findall(r"[^0-9]+", text)
        dense = len(text) - sum(len(run) for run in light)
        return [0] * (dense + sum(-(-len(run) // 4) for run in light))


def _digit_heavy_log(n: int = 400) -> list[str]:
    # sshd lines with the syslog prefix the inserted line borrows, each ending in 24 digits
    return [f"Dec 10 06:{i // 60 % 60:02d}:{i % 60:02d} LabSZ sshd[{24000 + i}]: session "
            f"{str(7 ** (i % 50 + 60))[:24]}" for i in range(n)]


def _s6_slot(lines, tok, d, r):
    """(needle, body builder) of S6 slot (d, r) on `lines`, as build_tasks makes them."""
    hay = Haystack.from_lines(lines, tok)
    n = make_log_needle(d, r, used=scan_log(lines))
    return n, _body_builder(Scenario.S6, n, DEPTHS[d], slot_start(d, r, len(hay.sources)), tok,
                            [], None, lines, hay, SEED, None, None, None, {})


def _s6_doc(prompt: str) -> list[str]:
    return prompt[len("<user>"):prompt.index("\n\n")].split("\n")


def _is_edge_cut(refit: list[str], built: list[str], sentence: str) -> bool:
    """`refit` is the builder's document `built` with only edge lines cut: its last line
    (start kept) and lines after it dropped, or, when the inserted line is last, its first
    line (end kept) and lines before it dropped."""
    k = len(refit)
    if k > len(built):
        return False
    if sentence not in built[-1]:   # cut at the end
        return refit[:-1] == built[:k - 1] and built[k - 1].startswith(refit[-1])
    return refit[1:] == built[len(built) - k + 1:] and built[len(built) - k].endswith(refit[0])


def _matches_a_bigger_body(prompt, n, body, length, tok) -> bool:
    """The refit document is an edge cut of the builder's document for the first body target
    (base + 0, 32, 64, ...) whose prompt reaches `length` tokens, not of any other."""
    base = length - len(tok.tokenize(make_prompt("", n.question, tok)))
    for extra in (0, 32, 64, 128, 256, 512, 1024, 2048):
        doc = body(base + extra)[0]
        if len(tok.tokenize(make_prompt(doc, n.question, tok))) >= length:
            built, refit = doc.split("\n"), _s6_doc(prompt)
            return len(built) >= len(refit) and _is_edge_cut(refit, built, n.sentence)
    return False


def test_s6_slots_the_first_fit_misses_are_refit_by_cutting_an_edge_line(essays):
    lines = _digit_heavy_log()
    tok = DigitTokenizer()
    lengths = (512, 640, 768, 896, 1024)
    first = {}
    for length in lengths:
        for d in range(len(DEPTHS)):
            for r in range(REPS):
                n, body = _s6_slot(lines, tok, d, r)
                prompt, got, _ = _fit_prompt(body, n.question, length, tok)
                first[task_key("m", Scenario.S6, length, d, r)] = (prompt, got)
    missed = {k for k, (_, got) in first.items()
              if abs(got - int(k.split("|")[2])) > PROMPT_TOLERANCE}
    assert missed and len(missed) < len(first)   # both kinds of slot occur on this log
    refit: list[str] = []
    ts = build_tasks("m", (Scenario.S6,), essays, tok, lengths=lengths, log_lines=lines,
                     on_refit=refit.append)
    assert sorted(refit) == sorted(missed)
    for t in ts:
        assert abs(t.prompt_tokens - t.length) <= PROMPT_TOLERANCE
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))
        if t.key not in missed:
            assert t.prompt == first[t.key][0]   # the 1st-batch fit, byte for byte
            continue
        n, body = _s6_slot(lines, tok, t.depth_idx, t.rep)
        assert sum(n.sentence in line for line in _s6_doc(t.prompt)) == 1
        assert _matches_a_bigger_body(t.prompt, n, body, t.length, tok), t.key


def test_s6_refit_cuts_the_first_line_when_the_inserted_line_is_last():
    lines = _digit_heavy_log(200)
    tok = DigitTokenizer()
    n, body = _s6_slot(lines, tok, len(DEPTHS) - 1, 0)   # depth 1.0: the inserted line last
    misses = [length for length in range(300, 1500, 7)
              if abs(_fit_prompt(body, n.question, length, tok)[1] - length) > PROMPT_TOLERANCE]
    assert misses
    for length in misses:
        prompt, got = _refit_log_prompt(body, n.sentence, n.question, length, tok)
        assert abs(got - length) <= PROMPT_TOLERANCE and got == len(tok.tokenize(prompt))
        doc = _s6_doc(prompt)
        assert doc[-1].endswith(n.sentence)
        assert any(src.endswith(doc[0]) for src in lines)   # the first line keeps its end
        assert _matches_a_bigger_body(prompt, n, body, length, tok)


def test_s6_refit_nearest_on_its_own_counts():
    # the cut stops at the character whose prompt is nearest the length (the shorter on a tie):
    # one character more or fewer is no nearer
    lines = _digit_heavy_log(200)
    tok = DigitTokenizer()
    n, body = _s6_slot(lines, tok, 2, 1)
    for length in range(300, 1200, 37):
        prompt, got = _refit_log_prompt(body, n.sentence, n.question, length, tok)
        doc = _s6_doc(prompt)
        assert abs(got - length) <= PROMPT_TOLERANCE
        last = doc[-1]
        src = next(s for s in lines if s.startswith(last))
        if len(last) < len(src):
            longer = make_prompt("\n".join([*doc[:-1], src[:len(last) + 1]]), n.question, tok)
            assert abs(len(tok.tokenize(longer)) - length) >= abs(got - length)
        if len(last) > 1:
            shorter = make_prompt("\n".join([*doc[:-1], last[:-1]]), n.question, tok)
            assert abs(len(tok.tokenize(shorter)) - length) >= abs(got - length)


def test_s6_refit_raises_rather_than_cut_the_inserted_line_or_grow_forever():
    tok = DigitTokenizer()
    sentence = "sshd[4242]: Accepted publickey for jenkins from 192.0.2.7 port 4242 ssh2"
    # the inserted line alone is longer than the length: the other line goes, then nothing is
    # left to cut but the inserted line
    too_long = ("Dec 10 06:00:00 LabSZ sshd[1]: session 12\nDec 10 06:00:01 LabSZ "
                + sentence + " " + "9" * 400)
    with pytest.raises(ValueError, match="inserted line"):
        _refit_log_prompt(lambda body: (too_long, ()), sentence, "Q?", 100, tok)
    # a builder whose document never reaches the length
    with pytest.raises(ValueError, match="does not reach"):
        _refit_log_prompt(lambda body: ("Dec 10 06:00:01 LabSZ " + sentence, ()), sentence,
                          "Q?", 5000, tok)
