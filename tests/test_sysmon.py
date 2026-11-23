"""Tests for memcliff/sysmon.py: S8 (post-hoc batch 5), the SHA256 of a real process record in a
real Sysmon log.

Unit tests read tests/fixtures/sysmon_tiny.csv (synthetic: made-up values in some of the real
column names) or hand-made logs. The tests marked `real` read the pinned real file
data/sysmon/evtx_data.csv (scripts/fetch_data.sh sysmon; GPL-3.0, never committed) and are
skipped without it.
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import pytest

from conftest import SYSMON_TINY, CharTokenizer, synthetic_sysmon_csv
from memcliff.config import DEPTHS, REPS, Scenario
from memcliff.needles import Needle
from memcliff.sysmon import (
    S8_ERROR_KINDS, S8_N_CANDIDATES, SYSMON_BYTES, SYSMON_FIELDS, SYSMON_PATH, SYSMON_SHA256,
    SYSMON_URL, S8Target, SysmonLog, build_sysmon_document, load_sysmon, make_s8_needle,
    parse_sysmon, render_event, s8_error_kind, s8_question, s8_slot_target,
)
from memcliff.tasks import PROMPT_TOLERANCE, _body_builder, _fit_prompt, build_tasks

REPO = Path(__file__).resolve().parent.parent
REAL = REPO / SYSMON_PATH
real = pytest.mark.skipif(not REAL.is_file(),
                          reason=f"{SYSMON_PATH} not found (scripts/fetch_data.sh sysmon)")
# answer lines (indices into SysmonLog.lines) of slots k = 0, 6, 18, 24 in the real file
# (counted by this code when S8 was added)
REAL_SLOT_LINES = {0: 535, 6: 1327, 18: 3692, 24: 4626}

TINY_TEXT = SYSMON_TINY.read_text(encoding="utf-8")
# SHA256 values in the tiny fixture (made up)
A = "4D5CFE0AEB175C08C15BB01E09AF37C9DBF4E5B69DC6ED229296B982DD22AFFA"  # row 1, a candidate
B = "4A171C81DC4B1E0E61CBC61D4464F763CEFFAC3FAB255777B5ED4C5A354FC0E5"  # row 4; row 9 lowercase
C = "2ED6D1DA3E63D3B510EA3FE4F03F2FC70047AF7FBC378CFD77AA10C2773420B5"  # row 5, a candidate
E = "6233C7F35136F5EB6F67C7B5629A59AD556B4F2E40BB50B74104047F41DBFD4C"  # row 8, a candidate
F = "904BA2550DC2DF1D955635BD870354CC3E933570B6027CCA7ADDDE25D9787F96"  # row 12, a candidate


@pytest.fixture(scope="module")
def tiny() -> SysmonLog:
    return parse_sysmon(TINY_TEXT)


# ---------------------------------------------------------------- constants
def test_constants():
    assert SYSMON_URL == ("https://raw.githubusercontent.com/sbousseaden/EVTX-ATTACK-SAMPLES/"
                          "ed4832530e363c153535100047db8e4b05546d3d/evtx_data.csv")
    assert SYSMON_BYTES == 4262506
    assert SYSMON_SHA256 == "9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff"
    assert SYSMON_PATH == "data/sysmon/evtx_data.csv"
    assert S8_N_CANDIDATES == 111
    assert Scenario.S8.value == "S8" and tuple(Scenario)[-1] is Scenario.S8


def test_sysmon_fields():
    assert SYSMON_FIELDS == (
        "SystemTime", "Computer", "Channel", "EventID", "RuleName", "UtcTime", "ProcessGuid",
        "ProcessId", "Image", "FileVersion", "Description", "Product", "Company",
        "OriginalFileName", "CommandLine", "CurrentDirectory", "User", "LogonGuid", "LogonId",
        "TerminalSessionId", "IntegrityLevel", "Hashes", "ParentProcessGuid", "ParentProcessId",
        "ParentImage", "ParentCommandLine", "ImageLoaded", "Signed", "Signature",
        "SignatureStatus", "Protocol", "Initiated", "SourceIp", "SourceHostname", "SourcePort",
        "DestinationIp", "DestinationHostname", "DestinationPort", "TargetFilename",
        "CreationUtcTime", "EventType", "TargetObject", "Details", "SourceProcessGuid",
        "SourceProcessId", "SourceImage", "TargetProcessGuid", "TargetProcessId", "TargetImage",
        "GrantedAccess", "CallTrace", "SubjectUserSid", "SubjectUserName", "SubjectDomainName",
        "SubjectLogonId", "TargetUserSid", "TargetUserName", "TargetDomainName", "TargetLogonId",
        "LogonType", "LogonProcessName", "AuthenticationPackageName", "WorkstationName",
        "IpAddress", "IpPort", "ShareName", "ShareLocalPath", "RelativeTargetName", "ObjectType",
        "AccessMask", "AccessList", "ServiceName", "ImagePath", "ServiceType", "StartType",
        "AccountName", "PipeName", "Query", "QueryName", "QueryResults")
    # the spec's minimum: event head and the process-creation fields
    for name in ("SystemTime", "Computer", "Channel", "EventID", "UtcTime", "Image", "ProcessId",
                 "CommandLine", "ParentImage", "ParentProcessId", "User", "Hashes"):
        assert name in SYSMON_FIELDS
    # data-set columns and the event head's ProcessID are not log content
    assert not {"", "EVTX_FileName", "EVTX_Tactic", "ProcessID"} & set(SYSMON_FIELDS)


# ---------------------------------------------------------------- lines
def test_render_event_order_and_cleaning():
    row = {"": "7", "UtcTime": "2020-01-01 00:00:00.000", "EVTX_FileName": "x.evtx",
           "EVTX_Tactic": "Execution", "ProcessID": "1904", "Image": "C:\\a.exe",
           "EventID": " 1 ", "Computer": "PC", "CommandLine": "a.exe\r\n\t-x\t\t-y  ",
           "Description": " \t ", "processId": "9", "Hashes": "SHA1=AB12,SHA256=CD34",
           "ProcessId": "42", "Unknown": "u", "User": None, "Product": "Two  spaces",
           "SystemTime": "2020-01-01 00:00:00.5"}
    assert render_event(row) == (
        "SystemTime=2020-01-01 00:00:00.5 Computer=PC EventID=1 UtcTime=2020-01-01 00:00:00.000 "
        "ProcessId=42 Image=C:\\a.exe Product=Two  spaces CommandLine=a.exe -x -y "
        "Hashes=SHA1=AB12,SHA256=CD34")
    assert render_event({}) == ""


def test_tiny_lines(tiny):
    assert len(tiny.lines) == 14
    assert tiny.lines[0] == ("SystemTime=2020-03-02 08:00:01.100000 Computer=WS01.lab.test "
                             "Channel=Security EventID=4624 ProcessId=0x00000264")
    assert tiny.lines[1] == (
        "SystemTime=2020-03-02 08:00:02.210000 Computer=WS01.lab.test "
        "Channel=Microsoft-Windows-Sysmon/Operational EventID=1 UtcTime=2020-03-02 08:00:02.200 "
        "ProcessId=3001 Image=C:\\Tools\\alpha.exe Description=Alpha tool "
        "CommandLine=alpha.exe   --run --fast User=LAB\\alice "
        "Hashes=SHA1=934BB3676FFCFC35BCB63C014F8E62DB1AB7B02F,MD5=53679ECE8C1C15613BE8F5F9CF6F983D,"
        f"SHA256={A},IMPHASH=EAA4CDFE97EA243469E364EA7477F083 "
        "ParentProcessId=2000 ParentImage=C:\\Windows\\explorer.exe")
    assert " EventID=1 UtcTime=" in tiny.lines[5] and "Description=" not in tiny.lines[5]
    assert " Description=Fox tool CommandLine=foxtrot.exe -q " in tiny.lines[8]
    assert f" TargetFilename=C:\\Samples\\{B.lower()}.bin" in tiny.lines[9]
    assert ' CommandLine=golf.exe "C:\\My Files\\a,b.txt" ' in tiny.lines[12]
    assert tiny.lines[13] == ("SystemTime=2020-03-02 08:00:13.410000 Computer=WS01.lab.test "
                              "Channel=Application EventID=1040")
    for line in tiny.lines:
        assert line.startswith("SystemTime=") and line == line.strip()
        assert not re.search(r"[\r\n\t]", line)
        assert "EVTX_" not in line and "lab_" not in line and "ProcessID=" not in line
        assert "Lateral Movement" not in line and "Exfiltration" not in line


# ---------------------------------------------------------------- candidates
def test_tiny_candidates(tiny):
    assert tiny.candidates == (
        S8Target(1, "C:\\Tools\\alpha.exe", "2020-03-02 08:00:02.200", "3001", A.lower()),
        S8Target(5, "C:\\Tools\\delta.exe", "2020-03-02 08:00:05.500", "3004", C.lower()),
        S8Target(8, "C:\\Tools\\foxtrot.exe", "2020-03-02 08:00:08.800", "3006", E.lower()),
        S8Target(12, "C:\\Tools\\golf.exe", "2020-03-02 08:00:12.300", "3007", F.lower()))


def _rows(log: SysmonLog) -> list[int]:
    return [t.line_idx for t in log.candidates]


@pytest.mark.parametrize("old, new, row", [
    # row 2 is an image load (EventID 7): as a process creation it would be one
    (",lab_alpha.evtx,Execution,7,", ",lab_alpha.evtx,Execution,1,", 2),
    # row 3 has no SHA256
    ('MD5=1781ED19604C08617824067EA37359FB"',
     'MD5=1781ED19604C08617824067EA37359FB,SHA256=' + "AB" * 32 + '"', 3),
    # row 4's SHA256 is in row 9 too (lowercase, in a file name): twice in the file
    (f"C:\\Samples\\{B.lower()}.bin", "C:\\Samples\\cert.bin", 4),
    # row 6 shares (UtcTime, ProcessId, Image) with row 7: any one of them told apart frees it
    ("1904,3005,2020-03-02 08:00:06.620000,,LAB\\bob,2020-03-02 08:00:06.600",
     "1904,3005,2020-03-02 08:00:06.620000,,LAB\\bob,2020-03-02 08:00:06.700", 6),
    ("1904,3005,2020-03-02 08:00:06.620000", "1904,3015,2020-03-02 08:00:06.620000", 6),
    (",7,,C:\\Tools\\echo.exe,", ",7,,C:\\Tools\\echo2.exe,", 6),
], ids=["event-id", "no-sha256", "sha256-twice", "key-utctime", "key-processid", "key-image"])
def test_each_rule_excludes_its_row(tiny, old, new, row):
    assert TINY_TEXT.count(old) == 1
    assert row not in _rows(tiny)
    assert _rows(parse_sysmon(TINY_TEXT.replace(old, new))) == sorted(_rows(tiny) + [row])


def test_slot_target_formula(tiny):
    n = len(tiny.candidates)
    for k in range(len(DEPTHS) * REPS):
        assert s8_slot_target(tiny, *divmod(k, REPS)) == tiny.candidates[round(k * (n - 1) / 24)]
    # Python's round (half to even): k 4 -> 0.5 -> 0, 12 -> 1.5 -> 2, 20 -> 2.5 -> 2
    picked = [tiny.candidates.index(s8_slot_target(tiny, *divmod(k, REPS)))
              for k in (0, 4, 5, 12, 20, 21, 24)]
    assert picked == [0, 0, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="no S8 candidates"):
        s8_slot_target(SysmonLog(("SystemTime=x",), ()), 0, 0)


def test_question_and_needle(tiny):
    t = tiny.candidates[0]
    assert s8_question(t) == ("What is the SHA256 hash of the process C:\\Tools\\alpha.exe started "
                              "at 2020-03-02 08:00:02.200 with process ID 3001?")
    assert make_s8_needle(tiny, 0, 0) == Needle(Scenario.S8, "C:\\Tools\\alpha.exe", A.lower(),
                                                tiny.lines[1], s8_question(t))
    for t in tiny.candidates:   # the question's values are in the answer line as they are
        line = tiny.lines[t.line_idx]
        assert f" UtcTime={t.utc_time} ProcessId={t.process_id} Image={t.image} " in line
        assert " Hashes=" in line and f"SHA256={t.sha256.upper()}" in line


def test_load_sysmon_checks_the_sha256():
    tiny_sha = hashlib.sha256(SYSMON_TINY.read_bytes()).hexdigest()
    with pytest.raises(ValueError) as e:
        load_sysmon(SYSMON_TINY)
    assert tiny_sha in str(e.value) and SYSMON_SHA256 in str(e.value)
    assert load_sysmon(SYSMON_TINY, check_sha=False) == parse_sysmon(TINY_TEXT)


def test_parse_sysmon_reads_a_field_over_the_csv_default_limit():
    old = csv.field_size_limit(131072)   # the csv module's default
    try:
        log = parse_sysmon("EventID,CommandLine\n1," + "x" * 200_000 + "\n")
    finally:
        csv.field_size_limit(old)
    assert log.lines == ("EventID=1 CommandLine=" + "x" * 200_000,)


# ---------------------------------------------------------------- documents
def _hex(i: int) -> str:
    return hashlib.sha256(f"line {i}".encode()).hexdigest().upper()   # made up


@pytest.fixture
def ring() -> SysmonLog:
    """30 hand-made lines of 40-60 tokens (CharTokenizer), each with its own SHA256."""
    lines = tuple(f"SystemTime=2021-01-01 00:00:{i:02d} EventID=1 Image=C:\\Lab\\p{i}.exe "
                  f"Hashes=SHA256={_hex(i)} CommandLine=" + " ".join(["run"] * (3 + i % 5))
                  for i in range(30))
    targets = tuple(S8Target(i, f"C:\\Lab\\p{i}.exe", f"2021-01-01 00:00:{i:02d}", str(i),
                             _hex(i).lower()) for i in range(30))
    return SysmonLog(lines, targets)


def _split(doc: str, answer_line: str) -> tuple[list[str], list[str]]:
    lines = doc.split("\n")
    i = lines.index(answer_line)
    return lines[:i], lines[i + 1:]


def _cost(tok, lines: list[str]) -> int:
    """Tokens of `lines` counted one by one, each with its '\\n' separator."""
    return sum(len(tok.tokenize(line)) + len(tok.tokenize("\n")) for line in lines)


@pytest.mark.parametrize("depth", DEPTHS)
@pytest.mark.parametrize("body", [10, 60, 300, 701, 1200])
def test_answer_line_whole_once_at_its_depth(ring, depth, body):
    tok = CharTokenizer()
    answer_line = ring.lines[10]
    t = len(tok.tokenize(answer_line))
    doc, _ = build_sysmon_document(ring, ring.candidates[10], body, depth, tok)
    assert doc.count(answer_line) == 1
    front, back = _split(doc, answer_line)
    if depth == 0.0:
        assert front == []
    if depth == 1.0:
        assert back == []
    # the lines before it (with their separators) hold round(depth * (body - t)) tokens, the
    # lines after it the rest
    before = round(depth * max(body - t, 0))
    assert abs(_cost(tok, front) - before) <= 1
    assert abs(_cost(tok, back) - max(body - t - before, 0)) <= 1


def test_only_the_edge_lines_are_cut(ring):
    tok = CharTokenizer()
    n, idx = len(ring.lines), 10
    doc, _ = build_sysmon_document(ring, ring.candidates[idx], 900, 0.5, tok)
    front, back = _split(doc, ring.lines[idx])
    # every other line is a log line as it is, in the log's order around the answer line
    assert front[1:] == [ring.lines[(idx - k) % n] for k in range(len(front) - 1, 0, -1)]
    assert back[:-1] == [ring.lines[(idx + k) % n] for k in range(1, len(back))]
    # the first line is the end of the log line before them, the last the start of the one after
    first_full, last_full = ring.lines[(idx - len(front)) % n], ring.lines[(idx + len(back)) % n]
    assert first_full.endswith(front[0]) and 0 < len(front[0]) < len(first_full)
    assert last_full.startswith(back[-1]) and 0 < len(back[-1]) < len(last_full)


def test_a_very_long_edge_line_is_cut_not_dropped():
    # review focus 1: an edge line of thousands of characters (the real data's longest line is
    # about 5,800) is cut to the room left, so the document still has its length
    tok = CharTokenizer()
    long_before = "SystemTime=1 EventID=1 CommandLine=powershell -enc " + "QUJD" * 1450
    long_after = "SystemTime=3 EventID=1 CommandLine=cmd /c " + "echo x & " * 650
    answer_line = f"SystemTime=2 EventID=1 Image=C:\\a.exe Hashes=SHA256={_hex(0)}"
    lines = ("SystemTime=0 EventID=4624", long_before, answer_line, long_after,
             "SystemTime=4 EventID=4624")
    log = SysmonLog(lines, (S8Target(2, "C:\\a.exe", "2", "1", _hex(0).lower()),))
    for body in (300, 1000, 1900):
        doc, _ = build_sysmon_document(log, log.candidates[0], body, 0.5, tok)
        front, back = _split(doc, answer_line)
        assert len(front) == 1 and long_before.endswith(front[0])
        assert 0 < len(front[0]) < len(long_before)
        assert len(back) == 1 and long_after.startswith(back[0])
        assert 0 < len(back[0]) < len(long_after)
        assert abs(len(tok.tokenize(doc)) - body) <= 3


def test_lines_wrap_around_the_end_of_the_log(ring):
    tok = CharTokenizer()
    # before answer line 1: line 0, then the last lines of the log
    doc, _ = build_sysmon_document(ring, ring.candidates[1], 600, 1.0, tok)
    front, back = _split(doc, ring.lines[1])
    assert back == [] and front[-2:] == [ring.lines[29], ring.lines[0]]
    assert front[1:-2] == list(ring.lines[30 - len(front) + 2:29])
    # after answer line 28: line 29, then the first lines of the log
    doc, _ = build_sysmon_document(ring, ring.candidates[28], 600, 0.0, tok)
    front, back = _split(doc, ring.lines[28])
    assert front == [] and back[:3] == [ring.lines[29], ring.lines[0], ring.lines[1]]


def _whole_log_body(tok, log: SysmonLog, idx: int) -> int:
    """The body that every line of `log` but answer line `idx` just fills on one side."""
    others = [line for i, line in enumerate(log.lines) if i != idx]
    return len(tok.tokenize(log.lines[idx])) + _cost(tok, others)


def test_a_full_circle_is_an_error(ring):
    tok = CharTokenizer()
    body = _whole_log_body(tok, ring, 5)
    # every other line just fits on one side: the whole log, ending with the answer line
    doc, _ = build_sysmon_document(ring, ring.candidates[5], body, 1.0, tok)
    assert doc.split("\n") == [ring.lines[(5 + k) % 30] for k in range(1, 31)]
    for depth in (0.0, 1.0):
        with pytest.raises(ValueError, match="full circle"):
            build_sysmon_document(ring, ring.candidates[5], body + 1, depth, tok)


class DenseTokenizer(CharTokenizer):
    """Four tokens per character."""

    def tokenize(self, text):
        return [0] * (4 * len(text))


@pytest.mark.parametrize("room, depth, doc", [
    (1, 1.0, "TTTTT"), (4, 1.0, "TTTTT"),           # nothing is nearest (4: a tie, the shorter)
    (5, 1.0, "b\nTTTTT"), (7, 1.0, "b\nTTTTT"),     # 1 character of the line before
    (10, 1.0, "b\nTTTTT"), (11, 1.0, "bb\nTTTTT"),  # 10: a tie between 1 and 2 characters
    (5, 0.0, "TTTTT\na"),                            # the start of the line after
])
def test_the_cut_part_is_the_one_nearest_the_room_left(room, depth, doc):
    # 4 tokens per character: the answer line has 20 tokens, and a part of k characters costs
    # 4k + 4 (its '\n'); no part (k = 0) costs nothing
    log = SysmonLog(("a" * 10, "b" * 10, "T" * 5), ())
    target = S8Target(2, "", "", "", "")
    assert build_sysmon_document(log, target, 20 + room, depth, DenseTokenizer())[0] == doc


def test_distractors_are_the_other_sha256_values_in_document_order():
    x1, x2, x3, x4 = (_hex(i) for i in range(1, 5))
    answer = _hex(0)
    lines = (f"EventID=1 Hashes=SHA1={'1' * 40},SHA256={answer},IMPHASH={'3' * 32}",
             f"EventID=7 Hashes=SHA256={x1}",
             f"EventID=1 Hashes=SHA1={'2' * 40},SHA256={x2}",
             f"EventID=7 Hashes=SHA256={x1}",                        # again
             f"EventID=11 TargetFilename=C:\\s\\{x3.lower()}.bin",  # not a SHA256= value
             f"EventID=1 Hashes=MD5={'4' * 32},SHA256={x4},IMPHASH={'5' * 32}",
             f"EventID=7 Hashes=SHA256={x3}0",                      # 65 hex digits
             f"EventID=7 Hashes=SHA256={x2.lower()}",               # again, lowercase
             f"EventID=7 Hashes=SHA256={answer}")                   # the answer again
    log = SysmonLog(lines, (S8Target(0, "C:\\a.exe", "t", "1", answer.lower()),))
    tok = CharTokenizer()
    body = _whole_log_body(tok, log, 0)
    doc, distractors = build_sysmon_document(log, log.candidates[0], body, 0.0, tok)
    assert doc == "\n".join(lines)
    assert distractors == (x1.lower(), x2.lower(), x4.lower())


class HexHeavyTokenizer(CharTokenizer):
    """Every digit and uppercase A-F costs a token, every other run of characters one token per
    4 (rounded up): hashes, GUIDs and times are far denser than the text around them, as with
    real tokenizers that split digits (Qwen2.5)."""

    def tokenize(self, text):
        light = re.findall(r"[^0-9A-F]+", text)
        dense = len(text) - sum(len(run) for run in light)
        return [0] * (dense + sum(-(-len(run) // 4) for run in light))


@pytest.mark.parametrize("depth", DEPTHS)
def test_an_edge_line_is_cut_by_its_own_token_count(depth):
    # fix round 1 (real tokenizer): the cut line's part is sized by counting its tokens, not by
    # the line's average characters per token, and the separators are counted, so each side
    # holds its share of the body within a token however dense the part where the cut falls
    log = parse_sysmon(synthetic_sysmon_csv(60))
    tok = HexHeavyTokenizer()
    target = log.candidates[10]
    answer_line = log.lines[target.line_idx]
    t = len(tok.tokenize(answer_line))
    for body in range(t + 7, t + 2400, 41):
        doc, _ = build_sysmon_document(log, target, body, depth, tok)
        front, back = _split(doc, answer_line)
        before = round(depth * (body - t))
        assert abs(_cost(tok, front) - before) <= 1, body
        assert abs(_cost(tok, back) - (body - t - before)) <= 1, body


_HEX_RUN8 = re.compile(r"[0-9A-Fa-f]{8,}")


class HexRunWordTokenizer(CharTokenizer):
    """A hex run of 8 or more characters costs one token per character, other text one token
    per whitespace-separated word: the density changes many times over inside a line."""

    def tokenize(self, text):
        n, pos = 0, 0
        for m in _HEX_RUN8.finditer(text):
            n += len(text[pos:m.start()].split()) + len(m.group(0))
            pos = m.end()
        return [0] * (n + len(text[pos:].split()))


def test_prompts_fit_with_a_tokenizer_dense_in_places(essays):
    # fix round 1: with a real tokenizer (Qwen2.5) a prompt missed 2048±16 because the cut fell
    # in a hash (here, before the fix: 79 tokens off at 8192); every slot fits at every length
    # tried, and nothing raises
    log = parse_sysmon(synthetic_sysmon_csv(400))
    tasks = build_tasks("m", (Scenario.S8,), essays, HexRunWordTokenizer(),
                        lengths=(2048, 4096, 8192), sysmon=log)
    assert len(tasks) == 75
    assert max(abs(t.prompt_tokens - t.length) for t in tasks) <= PROMPT_TOLERANCE


def test_a_longer_document_holds_the_shorter_one(ring):
    tok = CharTokenizer()
    idx = 12
    answer_line = ring.lines[idx]
    short, _ = build_sysmon_document(ring, ring.candidates[idx], 400, 0.5, tok)
    long_, _ = build_sysmon_document(ring, ring.candidates[idx], 900, 0.5, tok)
    sf, sb = _split(short, answer_line)
    lf, lb = _split(long_, answer_line)
    assert len(sf) >= 2 and len(sb) >= 2 and len(lf) > len(sf) and len(lb) > len(sb)
    # the shorter document's whole lines are the longer one's nearest lines, and its cut
    # edge lines are parts of the longer one's lines at the same places
    assert sf[1:] == lf[len(lf) - len(sf) + 1:] and lf[len(lf) - len(sf)].endswith(sf[0])
    assert sb[:-1] == lb[:len(sb) - 1] and lb[len(sb) - 1].startswith(sb[-1])


def test_line_counts_are_cached(ring):
    calls: list[str] = []

    class Counting(CharTokenizer):
        def tokenize(self, text):
            calls.append(text)
            return super().tokenize(text)

    tok, counts = Counting(), {}
    first = build_sysmon_document(ring, ring.candidates[3], 500, 0.5, tok, counts)
    # the document's whole lines, '\n' and the parts tried when cutting an edge line
    assert set(first[0].split("\n")[1:-1]) | {"\n"} <= set(counts)
    assert all(n == len(CharTokenizer().tokenize(text)) for text, n in counts.items())
    calls.clear()
    assert build_sysmon_document(ring, ring.candidates[3], 500, 0.5, tok, counts) == first
    assert calls == []


# ---------------------------------------------------------------- error kinds
ANSWER = _hex(100).lower()
SHA1_HERE, MD5_HERE, IMPHASH_HERE = "A1" * 20, "B2" * 16, "C3" * 16
SHA1_ELSEWHERE = "D4" * 20
DISTRACTOR = _hex(101)
PROMPT = "<user>" + "\n".join((
    "SystemTime=1 EventID=1 ProcessGuid={365ABB72-3D4A-5CBE-0000-0010FA0F0200} "
    f"Hashes=SHA1={SHA1_ELSEWHERE},SHA256={_hex(102)}",
    f"SystemTime=2 EventID=1 Image=C:\\a.exe Hashes=SHA1={SHA1_HERE},MD5={MD5_HERE},"
    f"SHA256={ANSWER.upper()},IMPHASH={IMPHASH_HERE} ParentImage=C:\\b.exe",
    f"SystemTime=3 EventID=7 Hashes=SHA256={DISTRACTOR}",
)) + "\n\nWhat is the SHA256 hash of ...? Answer with the exact value only.</user>"
DISTRACTORS = (_hex(102).lower(), DISTRACTOR.lower())


@pytest.mark.parametrize("output, kind", [
    (ANSWER.upper(), "correct"),
    (f"SHA256={ANSWER.upper()}", "correct"),
    ("I could not find that process in the log.", "refusal"),
    (DISTRACTOR, "matched_distractor"),
    (SHA1_HERE, "other_hash_same_line"),
    (MD5_HERE.lower(), "other_hash_same_line"),
    (f"IMPHASH={IMPHASH_HERE}", "other_hash_same_line"),
    (SHA1_ELSEWHERE, "in_document"),
    ("365ABB72", "in_document"),
    (ANSWER[:32], "partial"),                         # review focus 3: not in_document
    (ANSWER[:-1] + ("0" if ANSWER[-1] != "0" else "1"), "partial"),
    (_hex(103), "fabricated"),
    ("deadbeef", "fabricated"),
])
def test_s8_error_kind(output, kind):
    assert s8_error_kind(PROMPT, ANSWER, DISTRACTORS, output) == kind
    assert kind in S8_ERROR_KINDS


def test_s8_error_kinds():
    assert S8_ERROR_KINDS == ("correct", "refusal", "matched_distractor", "other_hash_same_line",
                              "in_document", "partial", "fabricated")


# ---------------------------------------------------------------- the real file
@pytest.fixture(scope="module")
def real_log() -> SysmonLog:
    return load_sysmon(REAL)


@real
def test_real_file_size_and_sha256():
    data = REAL.read_bytes()
    assert len(data) == SYSMON_BYTES and hashlib.sha256(data).hexdigest() == SYSMON_SHA256


@real
def test_real_lines_and_candidates(real_log):
    assert len(real_log.lines) == 4633
    assert len(real_log.candidates) == S8_N_CANDIDATES == 111
    slots = {k: s8_slot_target(real_log, *divmod(k, REPS)) for k in (0, 6, 18, 24)}
    assert {k: real_log.candidates.index(t) for k, t in slots.items()} == {
        0: 0, 6: 28, 18: 82, 24: 110}
    assert {k: t.line_idx for k, t in slots.items()} == REAL_SLOT_LINES


@real
def test_real_header_and_lines(real_log):
    with open(REAL, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert set(SYSMON_FIELDS) <= set(header)
    for line in real_log.lines:
        assert " ProcessID=" not in line and not line.startswith("ProcessID=")
        assert "EVTX_" not in line
    for t in real_log.candidates:
        line = real_log.lines[t.line_idx]
        assert f"SHA256={t.sha256.upper()}" in line
        assert f" UtcTime={t.utc_time} " in line and f" ProcessId={t.process_id} " in line
        assert f" Image={t.image} " in line


@real
def test_real_every_slot_fits_2048_and_one_fits_129024(real_log, essays):
    # review focus 4: with about 3 characters per token, all 25 slots are built at 2,048 tokens
    # (however long their answer lines), and a slot at 129,024
    tok = CharTokenizer()
    tasks = build_tasks("m", (Scenario.S8,), essays, tok, lengths=(2048,), sysmon=real_log)
    assert len(tasks) == 25
    for t in tasks:
        target = s8_slot_target(real_log, t.depth_idx, t.rep)
        assert abs(t.prompt_tokens - 2048) <= PROMPT_TOLERANCE
        assert t.answer == target.sha256 and t.prompt.count(real_log.lines[target.line_idx]) == 1
    target = s8_slot_target(real_log, 4, 4)
    needle = make_s8_needle(real_log, 4, 4)
    build = _body_builder(Scenario.S8, needle, DEPTHS[4], 0, tok, essays, None, None, None,
                          sysmon=real_log, s8_target=target)
    prompt, n, distractors = _fit_prompt(build, needle.question, 129024, tok)
    assert abs(n - 129024) <= PROMPT_TOLERANCE and prompt.count(needle.sentence) == 1
    assert needle.value not in distractors and len(distractors) > 50
