"""S8 (post-hoc batch 5): the SHA256 of a real process record in a real Sysmon log.

The log is the pinned `evtx_data.csv` of EVTX-ATTACK-SAMPLES (SYSMON_URL, GPL-3.0; fetched by
`scripts/fetch_data.sh sysmon` into SYSMON_PATH and never committed, nor the task files made
from it): one Windows event per CSV row. Each event becomes one line of `name=value` pairs
(render_event, the fields of SYSMON_FIELDS in that order), the lines in the CSV's row order.

The answer line of a slot is a real process creation (EventID 1) whose SHA256 occurs once in
the whole file and whose (UtcTime, ProcessId, Image) no other event has (the candidates, in
file order); slot k = depth_idx * REPS + rep takes candidate round(k * (n - 1) / 24), the same
at every length. Its document (build_sysmon_document) is the log read as a ring around the
answer line: the lines before it and after it in their order, the answer line at its depth by
tokens, only the first and the last line cut to fit. The distractors are the document's other
SHA256 values. The question names the process by its Image, UtcTime and ProcessId as the line
has them.

Nothing here is random: a task depends on the pinned file, the slot and the tokenizer (no seed,
no doc_shift, no slot_start). Spec: docs/posthoc_plan.md, "5차 사후 탐색 (2026-11-23)".
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from memcliff.config import DEPTHS, REPS, Scenario
from memcliff.needles import Needle
from memcliff.scoring import PARTIAL_THRESHOLD, score
from memcliff.tokenizer import Tokenizer

SYSMON_URL = ("https://raw.githubusercontent.com/sbousseaden/EVTX-ATTACK-SAMPLES/"
              "ed4832530e363c153535100047db8e4b05546d3d/evtx_data.csv")
SYSMON_BYTES = 4262506
SYSMON_SHA256 = "9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff"
SYSMON_PATH = "data/sysmon/evtx_data.csv"
S8_N_CANDIDATES = 111   # candidates of the pinned file (tests count them again)

# Fields of a line, in this order (all are columns of the pinned file). Left out: the data
# set's own columns (EVTX_FileName, EVTX_Tactic, the unnamed row number) and the event head's
# ProcessID, so "process ID" in the question can only be the event's ProcessId.
SYSMON_FIELDS: tuple[str, ...] = (
    "SystemTime", "Computer", "Channel", "EventID", "RuleName", "UtcTime", "ProcessGuid",
    "ProcessId", "Image", "FileVersion", "Description", "Product", "Company", "OriginalFileName",
    "CommandLine", "CurrentDirectory", "User", "LogonGuid", "LogonId", "TerminalSessionId",
    "IntegrityLevel", "Hashes", "ParentProcessGuid", "ParentProcessId", "ParentImage",
    "ParentCommandLine", "ImageLoaded", "Signed", "Signature", "SignatureStatus", "Protocol",
    "Initiated", "SourceIp", "SourceHostname", "SourcePort", "DestinationIp",
    "DestinationHostname", "DestinationPort", "TargetFilename", "CreationUtcTime", "EventType",
    "TargetObject", "Details", "SourceProcessGuid", "SourceProcessId", "SourceImage",
    "TargetProcessGuid", "TargetProcessId", "TargetImage", "GrantedAccess", "CallTrace",
    "SubjectUserSid", "SubjectUserName", "SubjectDomainName", "SubjectLogonId", "TargetUserSid",
    "TargetUserName", "TargetDomainName", "TargetLogonId", "LogonType", "LogonProcessName",
    "AuthenticationPackageName", "WorkstationName", "IpAddress", "IpPort", "ShareName",
    "ShareLocalPath", "RelativeTargetName", "ObjectType", "AccessMask", "AccessList",
    "ServiceName", "ImagePath", "ServiceType", "StartType", "AccountName", "PipeName", "Query",
    "QueryName", "QueryResults",
)

# Wrong answers of S8, counted apart (descriptive only), in the order s8_error_kind tries them
S8_ERROR_KINDS = ("correct", "refusal", "matched_distractor", "other_hash_same_line",
                  "in_document", "partial", "fabricated")

_FIELD_SIZE_LIMIT = 2**31 - 1   # csv's default (131,072 characters) is too small for some fields
_CONTROL = re.compile(r"[\r\n\t]+")
_SHA256 = re.compile(r"SHA256=([0-9A-Fa-f]{64})(?![0-9A-Fa-f])")
_HEX_RUN = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8,}(?![0-9a-fA-F])")
_HASHES = re.compile(r"(?<!\S)Hashes=(\S+)")


@dataclass(frozen=True)
class S8Target:
    """A candidate answer line: its index in SysmonLog.lines, the process's Image, UtcTime and
    ProcessId as the CSV has them, and its SHA256 in lowercase."""
    line_idx: int
    image: str
    utc_time: str
    process_id: str
    sha256: str


@dataclass(frozen=True)
class SysmonLog:
    """`lines`: one render_event line per CSV row, in row order; `candidates`: the S8
    answer lines, in file order."""
    lines: tuple[str, ...]
    candidates: tuple[S8Target, ...]


def render_event(row: Mapping[str, str | None]) -> str:
    """The event as one line: `name=value` for each field of SYSMON_FIELDS in that order,
    joined by single spaces. A value has each run of CR, LF and tab replaced by one space and
    is stripped; fields with an empty value, or not in `row`, are left out. Hashes stays as
    the CSV has it (uppercase, several algorithms)."""
    parts = []
    for name in SYSMON_FIELDS:
        value = _CONTROL.sub(" ", row.get(name) or "").strip()
        if value:
            parts.append(f"{name}={value}")
    return " ".join(parts)


def parse_sysmon(text: str) -> SysmonLog:
    """The lines and S8 candidates of a Sysmon CSV `text` (a header row, one event per row).

    A candidate is a row whose EventID (stripped) is "1", whose Hashes has SHA256= and 64 hex
    digits, that SHA256 occurring once in the whole `text` (any case, any column), and whose
    (UtcTime, ProcessId, Image) no other row has."""
    csv.field_size_limit(max(csv.field_size_limit(), _FIELD_SIZE_LIMIT))
    rows = list(csv.DictReader(io.StringIO(text, newline="")))
    lowered = text.lower()

    def key(row: Mapping[str, str | None]) -> tuple[str, str, str]:
        return row.get("UtcTime") or "", row.get("ProcessId") or "", row.get("Image") or ""

    keys = Counter(key(row) for row in rows)
    candidates = []
    for i, row in enumerate(rows):
        if (row.get("EventID") or "").strip() != "1":
            continue
        m = _SHA256.search(row.get("Hashes") or "")
        if m is None:
            continue
        sha256 = m.group(1).lower()
        if lowered.count(sha256) != 1 or keys[key(row)] != 1:
            continue
        utc_time, process_id, image = key(row)
        candidates.append(S8Target(i, image, utc_time, process_id, sha256))
    return SysmonLog(tuple(render_event(row) for row in rows), tuple(candidates))


def load_sysmon(path: Path, check_sha: bool = True) -> SysmonLog:
    """parse_sysmon of the file at `path` (UTF-8). With `check_sha`, a ValueError naming both
    values unless the sha256 of its bytes is SYSMON_SHA256 (the pinned file)."""
    data = Path(path).read_bytes()
    if check_sha:
        sha = hashlib.sha256(data).hexdigest()
        if sha != SYSMON_SHA256:
            raise ValueError(f"{path} has sha256 {sha}, not {SYSMON_SHA256} (the pinned "
                             "evtx_data.csv)")
    return parse_sysmon(data.decode("utf-8"))


def s8_slot_target(log: SysmonLog, depth_idx: int, rep: int) -> S8Target:
    """The answer line of slot (depth_idx, rep), at every length: with k = depth_idx * REPS +
    rep and n candidates, candidate round(k * (n - 1) / (len(DEPTHS) * REPS - 1)) (Python's
    round, half to even), so the 25 slots spread over the candidates from first to last."""
    n = len(log.candidates)
    if n == 0:
        raise ValueError("the Sysmon log has no S8 candidates")
    k = depth_idx * REPS + rep
    return log.candidates[round(k * (n - 1) / (len(DEPTHS) * REPS - 1))]


def s8_question(t: S8Target) -> str:
    return (f"What is the SHA256 hash of the process {t.image} started at {t.utc_time} "
            f"with process ID {t.process_id}?")


def make_s8_needle(log: SysmonLog, depth_idx: int, rep: int) -> Needle:
    """S8 target of a slot: key = Image, value = lowercase SHA256, sentence = its line."""
    t = s8_slot_target(log, depth_idx, rep)
    return Needle(Scenario.S8, t.image, t.sha256, log.lines[t.line_idx], s8_question(t))


def _part(line: str, chars: int, step: int) -> str:
    """The `chars` characters of `line` next to the answer line: its end on the side before
    it (step -1), its start on the side after it."""
    return line[len(line) - chars:] if step < 0 else line[:chars]


def _cut(line: str, gap: int, step: int, cost: Callable[[str], int]) -> str:
    """The part of `line` (_part) whose cost is nearest `gap`, the shorter on a tie; '' if no
    part is nearer than nothing (cost 0). `cost(line)` must exceed `gap` (the whole line does
    not fit). A part's cost is counted, not estimated from the line's average characters per
    token: hashes and GUIDs take many more tokens per character than the text around them, so
    an estimate can miss by tens of tokens and the prompt then misses its length. Bisection on
    the length assumes a longer part never costs less (true but for rare merges)."""
    lo, hi = 0, len(line)          # cost of lo <= gap < cost of hi
    lo_cost, hi_cost = 0, cost(line)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        c = cost(_part(line, mid, step))
        if c <= gap:
            lo, lo_cost = mid, c
        else:
            hi, hi_cost = mid, c
    chars = hi if hi_cost - gap < gap - lo_cost else lo
    return _part(line, chars, step) if chars else ""


def _fill(lines: tuple[str, ...], start: int, step: int, budget: int,
          cost: Callable[[str], int]) -> list[str]:
    """Lines start+step, start+2*step, ... (a ring), nearest first, whole while their costs
    total at most `budget`; then the part of the next line that fills the gap best (_cut: its
    end going backwards, its start going forwards), none if nothing is nearer. ValueError if
    the gap would need line `start` itself."""
    n = len(lines)
    out: list[str] = []
    total = 0
    for i in range(1, n):
        line = lines[(start + step * i) % n]
        c = cost(line)
        if total + c > budget:
            part = _cut(line, budget - total, step, cost)
            if part:
                out.append(part)
            return out
        out.append(line)
        total += c
    if total < budget:
        side = "before" if step < 0 else "after"
        raise ValueError(f"the Sysmon log has {total} tokens besides line {start}, fewer than "
                         f"the {budget} {side} it: the document would go a full circle")
    return out


def build_sysmon_document(log: SysmonLog, target: S8Target, body_tokens: int, depth: float,
                          tok: Tokenizer, counts: dict[str, int] | None = None,
                          ) -> tuple[str, tuple[str, ...]]:
    """The log around the answer line of `target` in about `body_tokens` tokens, with the
    answer line (whole) at `depth`: round(depth * (body_tokens - t)) tokens of the lines before
    it and the rest of the lines after it (t: the answer line's tokens), each side read in the
    log's order from the answer line outwards, past either end of the log to the other (a
    ring), only its outermost line cut (the end of the first line, the start of the last) to
    the part whose counted tokens fill the side best. Neither side goes round to the answer
    line (ValueError). Lines are joined by '\\n', and each line besides the answer line costs
    its tokens plus those of '\\n' (its separator); build_tasks' _fit_prompt measures the
    prompt and corrects the rest (tokens merging across lines).

    Returns (document, distractors): the document's SHA256= values other than the answer,
    lowercase, in document order, each once. `counts` caches the token counts of the lines,
    of the parts tried when cutting one and of '\\n' across calls on the same log and
    tokenizer (build_tasks passes one per scenario)."""
    counts = {} if counts is None else counts

    def count(text: str) -> int:
        n = counts.get(text)
        if n is None:
            n = counts[text] = len(tok.tokenize(text))
        return n

    sep = count("\n")

    def cost(line: str) -> int:
        return count(line) + sep

    answer_line = log.lines[target.line_idx]
    t = count(answer_line)
    before = round(depth * max(body_tokens - t, 0))
    after = max(body_tokens - t - before, 0)
    front = _fill(log.lines, target.line_idx, -1, before, cost)
    back = _fill(log.lines, target.line_idx, 1, after, cost)
    doc = "\n".join([*reversed(front), answer_line, *back])
    distractors: dict[str, None] = {}
    for m in _SHA256.finditer(doc):
        value = m.group(1).lower()
        if value != target.sha256:
            distractors.setdefault(value)
    return doc, tuple(distractors)


def _other_hashes_of_answer_line(prompt: str, answer: str) -> set[str]:
    """Lowercase non-SHA256 values (SHA1, MD5, IMPHASH, ...) of the Hashes field of the
    prompt's line that has SHA256=<answer> (any case); empty if there is none."""
    needle = f"sha256={answer.lower()}"
    for line in prompt.split("\n"):
        if needle in line.lower():
            m = _HASHES.search(line)
            if m is None:
                return set()
            values = set()
            for part in m.group(1).split(","):
                name, sep, value = part.partition("=")
                if sep and value and name.upper() != "SHA256":
                    values.add(value.lower())
            return values
    return set()


def s8_error_kind(prompt: str, answer: str, distractors: tuple[str, ...], output: str) -> str:
    """The first of S8_ERROR_KINDS that fits the output (graded by scoring.score(S8, ...)):
    correct; refusal (no value extracted); matched_distractor (another line's SHA256 in the
    document); other_hash_same_line (a non-SHA256 value of the answer line's Hashes: SHA1, MD5,
    IMPHASH, ...); in_document (one of the prompt's maximal hex runs of 8 or more, lowercase);
    partial (char_match >= scoring.PARTIAL_THRESHOLD); fabricated (anything else)."""
    s = score(Scenario.S8, answer, output, distractors)
    if s.correct:
        return "correct"
    if s.extracted is None:
        return "refusal"
    if s.matched_distractor:
        return "matched_distractor"
    if s.extracted in _other_hashes_of_answer_line(prompt, answer):
        return "other_hash_same_line"
    if s.extracted in {m.group(0).lower() for m in _HEX_RUN.finditer(prompt)}:
        return "in_document"
    if s.char_match is not None and s.char_match >= PARTIAL_THRESHOLD:
        return "partial"
    return "fabricated"
