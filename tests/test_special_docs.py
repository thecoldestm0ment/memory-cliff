import re

import pytest

import memcliff.special_docs as special_docs
import memcliff.tasks as tasks_mod
from conftest import WhitespaceTokenizer
from memcliff.config import DEPTHS, REPLICATION_SEED, REPS, SEED, Scenario
from memcliff.haystack import slot_start
from memcliff.needles import _S2_AREAS, _S2_ROOMS, make_needle
from memcliff.special_docs import (
    build_log_document, build_lookalike_document, build_multikey_document,
    build_multikey_hash_document, make_log_needle, make_lookalike_needle, multikey_depths,
    multikey_distractors, multikey_hash_distractors, scan_log,
)
from memcliff.tasks import build_tasks, make_prompt

_DOC_NETS = ("192.0.2.", "198.51.100.", "203.0.113.")
_SLOTS = [(d, r) for d in range(len(DEPTHS)) for r in range(REPS)]


# ------------------------------------------------------------------ brief tests
def test_lookalike_counts_and_unique_keys(essays, tok):
    target = make_lookalike_needle(0, 0)
    doc, distractors = build_lookalike_document(essays, target, 4096, 0.5, 0, tok)
    assert len(distractors) >= 4096 // 256 - 1
    keys = re.findall(r"server-(\d{4})", doc); assert len(keys) == len(set(keys))
    assert target.value not in distractors


def test_log_needle_uses_documentation_ip():
    ip = make_log_needle(0, 0).value
    assert any(ip.startswith(p) for p in _DOC_NETS)


def test_log_document_contains_target_once(log_lines, tok):
    n = make_log_needle(1, 2)
    doc = build_log_document(log_lines, n.sentence, 2048, 0.25, 0, tok)
    assert doc.count(n.sentence) == 1


# ------------------------------------------------------------------ S4
def test_lookalike_needle_format():
    n = make_lookalike_needle(2, 3)
    assert n.scenario is Scenario.S4
    assert re.fullmatch(r"server-\d{4}", n.key) and re.fullmatch(r"\d{7}", n.value)
    assert n.sentence == f"The access code for {n.key} is {n.value}."
    assert n.question == f"What is the access code for {n.key}?"
    assert make_lookalike_needle(2, 3) == n


def test_lookalike_needle_keys_and_values_distinct_across_slots():
    ns = [make_lookalike_needle(d, r) for d, r in _SLOTS]
    assert len({n.key for n in ns}) == len(ns)
    assert len({n.value for n in ns}) == len(ns)


@pytest.mark.parametrize("body", [512, 1024, 4096])
def test_lookalike_distractor_count_and_distinctness(essays, tok, body):
    target = make_lookalike_needle(1, 1)
    doc, distractors = build_lookalike_document(essays, target, body, 0.75, 1, tok)
    assert len(distractors) == max(4, body // 256)
    assert len(set(distractors)) == len(distractors)
    assert target.value not in distractors
    pairs = re.findall(r"The access code for (server-\d{4}) is (\d{7})\.", doc)
    assert len(pairs) == len(distractors) + 1
    keys = [k for k, _ in pairs]
    assert len(set(keys)) == len(keys) and keys.count(target.key) == 1
    assert sorted(v for k, v in pairs if k != target.key) == sorted(distractors)
    assert doc.count(target.sentence) == 1


def test_lookalike_distractors_spread_and_target_at_depth(essays, tok):
    target = make_lookalike_needle(0, 0)
    doc, _ = build_lookalike_document(essays, target, 4096, 0.25, 0, tok)
    words = doc.split()
    idx = [i for i, w in enumerate(words) if re.fullmatch(r"server-\d{4}", w)]
    gaps = [b - a for a, b in zip(idx, idx[1:])]
    assert min(gaps) > 0 and max(gaps) < 3 * len(words) / len(idx)  # roughly even
    pos = words.index(target.key) / len(words)
    assert abs(pos - 0.25) < 0.05
    assert abs(len(tok.tokenize(doc)) - 4096) <= 16


def test_lookalike_deterministic(essays, tok):
    t = make_lookalike_needle(3, 4)
    a = build_lookalike_document(essays, t, 2048, 0.5, 4, tok)
    b = build_lookalike_document(essays, t, 2048, 0.5, 4, WhitespaceTokenizer())
    assert a == b


# ------------------------------------------------------------------ S7
# distractor grid points k (of k/7, k = 0..7) for each target depth: all but the point
# nearest the target (0.5 lies halfway between 3/7 and 4/7: the smaller k, 3)
_S7_GRID = {0.0: (1, 2, 3, 4, 5, 6, 7), 0.25: (0, 1, 3, 4, 5, 6, 7),
            0.5: (0, 1, 2, 4, 5, 6, 7), 0.75: (0, 1, 2, 3, 4, 6, 7),
            1.0: (0, 1, 2, 3, 4, 5, 6)}
_S7_SENTENCE = re.compile(r"The access code for the (.+?) is (\d{7})\.")


def test_multikey_depths_per_target_depth():
    assert {d: multikey_depths(d) for d in DEPTHS} == {
        d: tuple(k / 7 for k in ks) for d, ks in _S7_GRID.items()}


@pytest.mark.parametrize("seed", [SEED, REPLICATION_SEED])
def test_multikey_keys_and_values(seed):
    places = {f"{a} {r}" for a in _S2_AREAS for r in _S2_ROOMS}
    for d, r in _SLOTS:
        target = make_needle(Scenario.S7, d, r, seed=seed)
        inserts, values = multikey_distractors(target, DEPTHS[d], seed)
        assert len(inserts) == len(values) == 7
        pairs = [_S7_SENTENCE.fullmatch(sent).groups() for sent, _ in inserts]
        keys = [k for k, _ in pairs]
        # the target's sentence format; the 8 keys are different places
        assert _S7_SENTENCE.fullmatch(target.sentence).groups() == (target.key, target.value)
        assert set(keys) <= places and len(set(keys) | {target.key}) == 8
        # 7 different values, none the target's or starting with its first 3 digits
        assert [v for _, v in pairs] == list(values) and len(set(values)) == 7
        assert target.value not in values
        assert all(v[:3] != target.value[:3] for v in values)
        assert [depth for _, depth in inserts] == list(multikey_depths(DEPTHS[d]))


def test_multikey_deterministic(essays, tok):
    target = make_needle(Scenario.S7, 3, 4)
    a = multikey_distractors(target, DEPTHS[3])
    assert multikey_distractors(make_needle(Scenario.S7, 3, 4), DEPTHS[3]) == a
    other = make_needle(Scenario.S7, 3, 4, seed=REPLICATION_SEED)
    assert multikey_distractors(other, DEPTHS[3], REPLICATION_SEED)[1] != a[1]
    doc = build_multikey_document(essays, target, 2048, DEPTHS[3], 4, tok)
    assert build_multikey_document(essays, target, 2048, DEPTHS[3], 4,
                                   WhitespaceTokenizer()) == doc


@pytest.mark.parametrize("d", range(len(DEPTHS)))
def test_multikey_document_has_the_eight_sentences_once_in_order(essays, tok, d):
    target = make_needle(Scenario.S7, d, 1)
    depth = DEPTHS[d]
    inserts, values = multikey_distractors(target, depth)
    doc, got = build_multikey_document(essays, target, 2048, depth, 2, tok)
    assert got == values
    placed = sorted([(depth, target.sentence)] + [(dd, sent) for sent, dd in inserts])
    assert doc.count("The access code for the ") == 8
    assert all(doc.count(sent) == 1 for _, sent in placed)
    at = [doc.index(sent) for _, sent in placed]
    assert at == sorted(at)                        # in depth order through the document
    # each at the sentence boundary nearest its depth of the filler
    sentences = [sent for _, sent in placed]
    filler = len(doc.split()) - sum(len(sent.split()) for sent in sentences)
    for (dd, sent), i in zip(placed, at):
        before = doc[:i]
        before_words = len(before.split()) - sum(len(x.split()) for x in sentences
                                                 if x in before)
        assert abs(before_words / filler - dd) < 0.02, (dd, sent)
    assert abs(len(tok.tokenize(doc)) - 2048) <= 16


# ------------------------------------------------------------------ S7h
# S7h (post-hoc batch 4): the S7 document of the slot with lowercase 32-hex values
_S7H_SENTENCE = re.compile(r"The access code for the (.+?) is ([0-9a-f]{32})\.")
_ANY_ACCESS_SENTENCE = re.compile(r"The access code for the (.+?) is (\w+)\.")


@pytest.mark.parametrize("seed", [SEED, REPLICATION_SEED])
def test_multikey_hash_distractors_are_the_s7_ones_with_hash_values(seed):
    for d, r in _SLOTS:
        s7 = make_needle(Scenario.S7, d, r, seed=seed)
        target = make_needle(Scenario.S7H, d, r, seed=seed)
        inserts, values = multikey_hash_distractors(target, s7, DEPTHS[d], seed)
        s7_inserts, s7_values = multikey_distractors(s7, DEPTHS[d], seed)
        # the keys of the S7 distractors, in their order, at their depths
        pairs = [_S7H_SENTENCE.fullmatch(sent).groups() for sent, _ in inserts]
        assert [k for k, _ in pairs] == [_S7_SENTENCE.fullmatch(sent).group(1)
                                         for sent, _ in s7_inserts]
        assert ([depth for _, depth in inserts] == [depth for _, depth in s7_inserts]
                == list(multikey_depths(DEPTHS[d])))
        # 7 different values (lowercase 32-hex, by the pattern), none the target's or starting
        # with its first 3 characters
        assert [v for _, v in pairs] == list(values) and len(set(values)) == 7
        assert target.value not in values and not set(values) & set(s7_values)
        assert all(v[:3] != target.value[:3] for v in values)


def test_multikey_hash_deterministic(essays, tok):
    def pair(seed=SEED):
        return make_needle(Scenario.S7H, 3, 4, seed=seed), make_needle(Scenario.S7, 3, 4, seed=seed)
    a = multikey_hash_distractors(*pair(), DEPTHS[3])
    assert multikey_hash_distractors(*pair(), DEPTHS[3]) == a
    assert multikey_hash_distractors(*pair(REPLICATION_SEED), DEPTHS[3],
                                     REPLICATION_SEED)[1] != a[1]
    doc = build_multikey_hash_document(essays, *pair(), 2048, DEPTHS[3], 4, tok)
    assert build_multikey_hash_document(essays, *pair(), 2048, DEPTHS[3], 4,
                                        WhitespaceTokenizer()) == doc
    assert doc[1] == a[1]


def test_multikey_hash_needs_the_s7_target_of_its_slot():
    with pytest.raises(ValueError, match="S7 target"):
        multikey_hash_distractors(make_needle(Scenario.S7H, 0, 0), make_needle(Scenario.S7, 0, 1),
                                  DEPTHS[0])


# ------------------------------------------------------------------ S6
def test_log_needle_format():
    n = make_log_needle(0, 1)
    assert n.scenario is Scenario.S6
    m = re.fullmatch(r"sshd\[(\d+)\]: Accepted publickey for (\S+) from (\S+) port (\d+) ssh2",
                     n.sentence)
    assert m and m.group(2) == n.key and m.group(3) == n.value
    assert n.question == f"From which IP address did {n.key} log in with a public key?"
    assert make_log_needle(0, 1) == n


def test_log_needles_distinct_and_documentation_ips(log_lines):
    for lines in (None, log_lines):
        ns = [make_log_needle(d, r, log_lines=lines) for d, r in _SLOTS]
        assert len({n.key for n in ns}) == len(ns)
        assert len({n.value for n in ns}) == len(ns)
        assert all(n.value.startswith(_DOC_NETS) for n in ns)
        octet = [int(n.value.rsplit(".", 1)[1]) for n in ns]
        assert all(1 <= o <= 254 for o in octet)


def test_log_needle_skips_users_in_source_logs(log_lines):
    text = "\n".join(log_lines)
    plain = [make_log_needle(d, r) for d, r in _SLOTS]
    clashing = [n.key for n in plain if re.search(rf"\b{re.escape(n.key)}\b", text)]
    assert clashing, "fixture must contain at least one pool user name used by some slot"
    for d, r in _SLOTS:
        n = make_log_needle(d, r, log_lines=log_lines)
        assert not re.search(rf"\b{re.escape(n.key)}\b", text)


def test_log_needle_skips_ips_in_source_logs(log_lines):
    ip = make_log_needle(0, 0).value
    lines = log_lines + [f"Dec 10 08:00:00 LabSZ sshd[1]: Connection closed by {ip} [preauth]"]
    assert make_log_needle(0, 0, log_lines=lines).value != ip
    lines = log_lines + [f"Dec 10 08:00:00 LabSZ sshd[1]: Connection closed by {ip}0 [preauth]"]
    assert make_log_needle(0, 0, log_lines=lines).value == ip  # longer address: no clash


_PREFIX = re.compile(r"^\w{3}\s+\d+ \d\d:\d\d:\d\d \S+ ")


def _target_index(lines, sentence):
    (i,) = [i for i, l in enumerate(lines) if l.endswith(sentence)]
    return i


def test_log_document_order_offset_and_length(log_lines, tok):
    n = make_log_needle(2, 0)
    doc = build_log_document(log_lines, n.sentence, 1024, 0.5, 21, tok)
    lines = doc.split("\n")
    assert lines[0] == log_lines[21]           # the fifth argument is the first log line
    i = _target_index(lines, n.sentence)
    rest = lines[:i] + lines[i + 1:]
    for a, b in zip(rest, rest[1:-1]):
        assert log_lines[(log_lines.index(a) + 1) % len(log_lines)] == b
    assert abs(i / len(lines) - 0.5) < 0.1
    assert abs(len(tok.tokenize(doc)) - 1024) <= 16


def test_log_document_starts_at_slot_line(essays, log_lines, tok):
    # build_tasks: the S6 document of slot (depth_idx, rep) starts at log line
    # slot_start(depth_idx, rep, lines), the same line at every length; 25 different lines
    n_lines = len(log_lines)
    assert slot_start(3, 1, 20_000) == 12_800
    ts = build_tasks("m", (Scenario.S6,), essays, tok, log_lines=log_lines,
                     lengths=(256, 512), reps=REPS)
    first = {}
    for t in ts:
        n = make_log_needle(t.depth_idx, t.rep, log_lines=log_lines)
        lines = t.prompt.removeprefix("<user>").split("\n")
        filler = [ln for ln in lines if not ln.endswith(n.sentence)]
        first.setdefault((t.depth_idx, t.rep), set()).add(filler[0])
    assert first == {(d, r): {log_lines[slot_start(d, r, n_lines)]} for d, r in _SLOTS}
    assert len({slot_start(d, r, n_lines) for d, r in _SLOTS}) == 25


@pytest.mark.parametrize("depth, where", [(0.0, 0), (1.0, -1)])
def test_log_document_edges(log_lines, tok, depth, where):
    n = make_log_needle(0, 0)
    lines = build_log_document(log_lines, n.sentence, 512, depth, 0, tok).split("\n")
    assert lines[where].endswith(n.sentence)


@pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 1.0])
def test_log_target_takes_neighbour_prefix(log_lines, tok, depth):
    n = make_log_needle(1, 1)
    lines = build_log_document(log_lines, n.sentence, 1024, depth, 1, tok).split("\n")
    i = _target_index(lines, n.sentence)
    # nearest prefixed line: before, after, then one further out (the line just
    # before a depth-1.0 target is the cut-off last filler line)
    order = [j for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < len(lines)]
    prefixes = [m.group(0) for j in order if (m := _PREFIX.match(lines[j]))]
    assert lines[i] == prefixes[0] + n.sentence
    if depth < 1.0:
        assert _PREFIX.match(lines[i + 1] if i == 0 else lines[i - 1]).group(0) == prefixes[0]


def test_log_target_bare_without_syslog_prefix(tok):
    plain = [f"kernel: eth0 link up, speed {i} Mbps" for i in range(30)]
    n = make_log_needle(0, 0)
    lines = build_log_document(plain, n.sentence, 512, 0.5, 0, tok).split("\n")
    assert lines[_target_index(lines, n.sentence)] == n.sentence


def test_scan_log_matches_per_call_scan(log_lines):
    used = scan_log(log_lines)
    assert "jenkins" in used.users and "173.234.31.186" in used.ips
    for d, r in _SLOTS:
        assert make_log_needle(d, r, used=used) == make_log_needle(d, r, log_lines=log_lines)


# ------------------------------------------------------------------ build_tasks
SHORT = dict(lengths=(512, 1024), reps=2)


def test_build_tasks_s4(essays, tok):
    ts = build_tasks("m", (Scenario.S4,), essays, tok, **SHORT)
    assert len(ts) == 2 * len(DEPTHS) * 2
    for t in ts:
        target = make_lookalike_needle(t.depth_idx, t.rep)
        assert t.key == f"m|S4|{t.length}|{t.depth_idx}|{t.rep}"
        assert t.answer == target.value and t.prompt.count(target.sentence) == 1
        assert target.value not in t.distractors
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))


def test_build_tasks_s6(essays, tok, log_lines):
    ts = build_tasks("m", (Scenario.S6,), essays, tok, log_lines=log_lines, **SHORT)
    assert len(ts) == 2 * len(DEPTHS) * 2
    for t in ts:
        n = make_log_needle(t.depth_idx, t.rep, log_lines=log_lines)
        assert t.key == f"m|S6|{t.length}|{t.depth_idx}|{t.rep}"
        assert t.answer == n.value and t.prompt.count(n.sentence) == 1
        assert n.question in t.prompt and t.distractors == ()
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))


def _spy(monkeypatch, name, body_arg=2):
    """Record (body_tokens, result) of each call build_tasks makes to a builder (body_tokens:
    its positional argument `body_arg`)."""
    calls = []
    real = getattr(tasks_mod, name)

    def wrapper(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append((args[body_arg], out))
        return out
    monkeypatch.setattr(tasks_mod, name, wrapper)
    return calls


def test_build_tasks_s4_uses_public_builder_and_body_count(monkeypatch, essays, tok):
    calls = _spy(monkeypatch, "build_lookalike_document")
    (t,) = build_tasks("m", (Scenario.S4,), essays, tok, lengths=(2048,), reps=1)[2:3]
    target = make_lookalike_needle(t.depth_idx, t.rep)
    overhead = len(tok.tokenize(make_prompt("", target.question, tok)))
    # the last call of this cell is the one whose document is in the prompt
    cell = [c for c in calls if target.sentence in c[1][0]]
    body, (doc, distractors) = cell[-1]
    assert t.prompt == make_prompt(doc, target.question, tok)
    assert t.distractors == distractors
    # same body size through the public builder (fresh corpus) gives the same document
    start = slot_start(t.depth_idx, t.rep, len(essays))
    assert start == 1                                   # slot 10 of 25 over 4 essays
    assert build_lookalike_document(essays, target, body, DEPTHS[t.depth_idx], start,
                                    tok) == (doc, distractors)
    # count follows body tokens, not prompt length: 2048 // 256 would be 8
    assert abs(body - (2048 - overhead)) <= 16
    assert len(t.distractors) == max(4, body // 256) == 7


def test_build_tasks_s6_uses_public_builder(monkeypatch, essays, tok, log_lines):
    calls = _spy(monkeypatch, "build_log_document")
    ts = build_tasks("m", (Scenario.S6,), essays, tok, log_lines=log_lines,
                     lengths=(1024,), reps=1)
    for t in ts:
        n = make_log_needle(t.depth_idx, t.rep, log_lines=log_lines)
        body, doc = [c for c in calls if n.sentence in c[1]][-1]
        assert t.prompt == make_prompt(doc, n.question, tok)
        assert build_log_document(log_lines, n.sentence, body, DEPTHS[t.depth_idx],
                                  slot_start(t.depth_idx, t.rep, len(log_lines)), tok) == doc


def test_build_tasks_scans_log_once(monkeypatch, essays, tok, log_lines):
    count = {"n": 0}
    real = special_docs.scan_log

    def counting(lines):
        count["n"] += 1
        return real(lines)
    monkeypatch.setattr(special_docs, "scan_log", counting)
    monkeypatch.setattr(tasks_mod, "scan_log", counting)
    ts = build_tasks("m", (Scenario.S6,), essays, tok, log_lines=log_lines, **SHORT)
    assert count["n"] == 1 and len(ts) == 2 * len(DEPTHS) * 2


def test_build_tasks_s6_requires_log_lines(essays, tok):
    with pytest.raises(ValueError):
        build_tasks("m", (Scenario.S6,), essays, tok, **SHORT)


def test_build_tasks_s7(essays, tok):
    ts = build_tasks("m", (Scenario.S7,), essays, tok, lengths=(512, 1024, 2048), reps=REPS)
    assert len(ts) == 3 * len(DEPTHS) * REPS
    by_slot = {}
    for t in ts:
        target = make_needle(Scenario.S7, t.depth_idx, t.rep)
        _, values = multikey_distractors(target, DEPTHS[t.depth_idx])
        assert t.key == f"m|S7|{t.length}|{t.depth_idx}|{t.rep}" and t.scenario is Scenario.S7
        assert t.answer == target.value and t.distractors == values
        assert t.prompt.count(target.sentence) == 1
        assert t.prompt.count("The access code for the ") == 8
        assert t.prompt.endswith(f"\n\n{target.question} Answer with the exact value only.</user>")
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))
        by_slot.setdefault((t.depth_idx, t.rep), set()).add(t.distractors)
    # a slot has the same target and distractors at every length
    assert len(by_slot) == 25 and all(len(v) == 1 for v in by_slot.values())


def test_build_tasks_s7_uses_public_builder(monkeypatch, essays, tok):
    calls = _spy(monkeypatch, "build_multikey_document")
    ts = build_tasks("m", (Scenario.S7,), essays, tok, lengths=(1024,), reps=1)
    for t in ts:
        target = make_needle(Scenario.S7, t.depth_idx, t.rep)
        body, (doc, distractors) = [c for c in calls if target.sentence in c[1][0]][-1]
        assert t.prompt == make_prompt(doc, target.question, tok)
        assert t.distractors == distractors
        start = slot_start(t.depth_idx, t.rep, len(essays))
        assert build_multikey_document(essays, target, body, DEPTHS[t.depth_idx], start,
                                       tok) == (doc, distractors)


def test_build_tasks_s7_seed_and_doc_shift(tok):
    # as for S1-S4: the seed reaches the target and the distractors, and the document of
    # slot (d, r) starts at essay (slot_start + doc_shift) % number of essays
    essays = [f"Essay {i} opens here. " + "It has a few ordinary words in it. " * 20
              for i in range(49)]
    for seed, shift in ((SEED, 0), (REPLICATION_SEED, 1)):
        ts = build_tasks("m", (Scenario.S7,), essays, tok, lengths=(2048,), reps=REPS,
                         seed=seed, doc_shift=shift)
        for t in ts:
            target = make_needle(Scenario.S7, t.depth_idx, t.rep, seed=seed)
            assert t.answer == target.value
            assert t.distractors == multikey_distractors(target, DEPTHS[t.depth_idx], seed)[1]
        first = {(t.depth_idx, t.rep): int(re.search(r"Essay (\d+) opens here",
                                                     t.prompt).group(1)) for t in ts}
        assert first == {(d, r): (slot_start(d, r, 49) + shift) % 49 for d, r in _SLOTS}


def test_build_tasks_s7h(essays, tok):
    ts = build_tasks("m", (Scenario.S7H,), essays, tok, lengths=(512, 1024, 2048), reps=REPS)
    assert len(ts) == 3 * len(DEPTHS) * REPS
    by_slot = {}
    for t in ts:
        target = make_needle(Scenario.S7H, t.depth_idx, t.rep)
        s7 = make_needle(Scenario.S7, t.depth_idx, t.rep)
        _, values = multikey_hash_distractors(target, s7, DEPTHS[t.depth_idx])
        assert t.key == f"m|S7h|{t.length}|{t.depth_idx}|{t.rep}" and t.scenario is Scenario.S7H
        assert t.answer == target.value and t.distractors == values
        assert t.prompt.count(target.sentence) == 1
        assert t.prompt.count("The access code for the ") == 8
        assert t.prompt.endswith(f"\n\n{target.question} Answer with the exact value only.</user>")
        assert abs(t.prompt_tokens - t.length) <= 16
        assert t.prompt_tokens == len(tok.tokenize(t.prompt))
        by_slot.setdefault((t.depth_idx, t.rep), set()).add(t.distractors)
    # a slot has the same target and distractors at every length
    assert len(by_slot) == 25 and all(len(v) == 1 for v in by_slot.values())
    # deterministic: built again (another tokenizer object), the same tasks
    assert build_tasks("m", (Scenario.S7H,), essays, WhitespaceTokenizer(),
                       lengths=(512, 1024, 2048), reps=REPS) == ts


def test_build_tasks_s7h_uses_public_builder(monkeypatch, essays, tok):
    calls = _spy(monkeypatch, "build_multikey_hash_document", body_arg=3)
    ts = build_tasks("m", (Scenario.S7H,), essays, tok, lengths=(1024,), reps=1)
    for t in ts:
        target = make_needle(Scenario.S7H, t.depth_idx, t.rep)
        s7 = make_needle(Scenario.S7, t.depth_idx, t.rep)
        body, (doc, distractors) = [c for c in calls if target.sentence in c[1][0]][-1]
        assert t.prompt == make_prompt(doc, target.question, tok)
        assert t.distractors == distractors
        start = slot_start(t.depth_idx, t.rep, len(essays))
        assert build_multikey_hash_document(essays, target, s7, body, DEPTHS[t.depth_idx], start,
                                            tok) == (doc, distractors)


_NUMBERED_ESSAYS = [f"Essay {i} opens here. " + "It has a few ordinary words in it. " * 20
                    for i in range(49)]


def _first_essay(prompt: str) -> int:
    return int(re.search(r"Essay (\d+) opens here", prompt).group(1))


def _by_cell(tasks) -> dict:
    return {(t.length, t.depth_idx, t.rep): t for t in tasks}


def test_build_tasks_s7h_is_s7_with_other_values(tok):
    # the same cell (seed, depth, rep, length, doc_shift) of S7 and S7h: the 8 sentences found
    # in the document have the same keys in the same order, the target among them at the same
    # place, at the same depths of the same essays; only the values differ. One token per word:
    # a 32-hex value is as long as a 7-digit one, so putting the S7 values back into the S7h
    # prompt gives the S7 prompt exactly
    for seed, shift in ((SEED, 0), (REPLICATION_SEED, 1)):
        kw = dict(lengths=(1024, 2048), reps=REPS, seed=seed, doc_shift=shift)
        s7 = _by_cell(build_tasks("m", (Scenario.S7,), _NUMBERED_ESSAYS, tok, **kw))
        s7h = _by_cell(build_tasks("m", (Scenario.S7H,), _NUMBERED_ESSAYS, tok, **kw))
        assert s7.keys() == s7h.keys() and len(s7) == 2 * 25
        for cell, a in s7.items():
            b = s7h[cell]
            pa = _ANY_ACCESS_SENTENCE.findall(a.prompt)
            pb = _ANY_ACCESS_SENTENCE.findall(b.prompt)
            assert len(pa) == len(pb) == 8
            assert [k for k, _ in pa] == [k for k, _ in pb]
            va, vb = [v for _, v in pa], [v for _, v in pb]
            assert all(re.fullmatch(r"[1-9]\d{6}", v) for v in va)
            assert all(re.fullmatch(r"[0-9a-f]{32}", v) for v in vb)
            assert va.index(a.answer) == vb.index(b.answer)
            assert [v for v in vb if v != b.answer] == list(b.distractors)
            assert len(set(vb)) == 8 and not set(va) & set(vb)
            back = b.prompt
            for old, new in zip(vb, va):
                back = back.replace(old, new)
            assert back == a.prompt and a.prompt_tokens == b.prompt_tokens
            assert _first_essay(b.prompt) == (slot_start(cell[1], cell[2], 49) + shift) % 49


class _ChunkTokenizer(WhitespaceTokenizer):
    """ceil(len/3) tokens per word: a 32-hex value is 11 tokens, a 7-digit one 3."""

    def tokenize(self, text):
        base = super().tokenize  # outside the comprehension: zero-arg super() fails there before 3.12
        return [i for word in text.split() for j in range(0, len(word), 3)
                for i in base(word[j:j + 3])]


def _places(prompt: str) -> list[float]:
    """Share of the document's other words before each access-code sentence."""
    doc = prompt[len("<user>"):prompt.rindex("\n\n")]
    sentences = [m.group(0) for m in _ANY_ACCESS_SENTENCE.finditer(doc)]
    filler = len(doc.split()) - sum(len(s.split()) for s in sentences)
    return [(len(doc[:m.start()].split())
             - sum(len(s.split()) for s in sentences if s in doc[:m.start()])) / filler
            for m in _ANY_ACCESS_SENTENCE.finditer(doc)]


def test_build_tasks_s7h_with_longer_values_keeps_keys_depths_and_start():
    # a tokenizer that makes a hash longer than a 7-digit number: the S7h document has less
    # filler, but the same keys, order, depths and first essay as S7, within ±16 tokens
    tok = _ChunkTokenizer()
    kw = dict(lengths=(2048,), reps=REPS)
    s7 = _by_cell(build_tasks("m", (Scenario.S7,), _NUMBERED_ESSAYS, tok, **kw))
    s7h = _by_cell(build_tasks("m", (Scenario.S7H,), _NUMBERED_ESSAYS, tok, **kw))
    assert len(tok.tokenize(s7h[2048, 0, 0].answer)) == 11
    for cell, a in s7.items():
        b = s7h[cell]
        assert abs(b.prompt_tokens - 2048) <= 16 and b.prompt_tokens == len(tok.tokenize(b.prompt))
        assert ([k for k, _ in _ANY_ACCESS_SENTENCE.findall(a.prompt)]
                == [k for k, _ in _ANY_ACCESS_SENTENCE.findall(b.prompt)])
        assert _first_essay(a.prompt) == _first_essay(b.prompt)
        assert all(abs(x - y) < 0.02 for x, y in zip(_places(a.prompt), _places(b.prompt)))
        assert len(_places(b.prompt)) == 8
