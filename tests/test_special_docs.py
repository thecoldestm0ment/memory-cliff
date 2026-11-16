import re

import pytest

import memcliff.special_docs as special_docs
import memcliff.tasks as tasks_mod
from conftest import WhitespaceTokenizer
from memcliff.config import DEPTHS, REPS, Scenario
from memcliff.haystack import slot_start
from memcliff.special_docs import (
    build_log_document, build_lookalike_document, make_log_needle, make_lookalike_needle,
    scan_log,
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


def _spy(monkeypatch, name):
    """Record (body_tokens, result) of each call build_tasks makes to a builder."""
    calls = []
    real = getattr(tasks_mod, name)

    def wrapper(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append((args[2], out))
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
