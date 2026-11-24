"""Experiment tasks: one prompt (document + question) per grid cell.

Tasks are built once per model and replayed unchanged under every KV condition.
The needle of a cell depends only on (scenario, depth_idx, rep), and so does the
start of its document (essay, or log line, `haystack.slot_start(depth_idx, rep,
number of sources)`): a slot (depth_idx, rep) has the same answer and reads the same
text from the same place at every length ("same board" principle), while the 25 slots
start at different places of the corpus. S8 (post-hoc batch 5, `sysmon.py`) keeps the
principle its own way: a slot's answer line is one real line of the Sysmon log, and its
documents are the lines around it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from memcliff.config import DEPTHS, LENGTHS, REPS, SEED, Scenario
from memcliff.haystack import _CLOSE_ENOUGH, _MAX_MEASURES, Haystack, slot_start
from memcliff.needles import Needle, make_needle, make_phrase_needle
from memcliff.special_docs import (
    LogUsage, build_log_document, build_lookalike_document, build_multikey_document,
    build_multikey_hash_document, make_log_needle, make_lookalike_needle, scan_log,
)
from memcliff.sysmon import (
    S8Target, SysmonLog, build_sysmon_document, make_s8_needle, s8_slot_target,
)
from memcliff.tokenizer import Tokenizer

BodyBuilder = Callable[[int], tuple[str, tuple[str, ...]]]  # body tokens -> (doc, distractors)
# scenarios whose documents come from a special_docs or sysmon builder (through _fit_prompt)
_BODY_BUILT = (Scenario.S4, Scenario.S6, Scenario.S7, Scenario.S7H, Scenario.S8)

PROMPT_TOLERANCE = 16
ANSWER_INSTRUCTION = "Answer with the exact value only."
# Version of the task construction, written into each model's manifest by gen-tasks; run
# commands refuse task files of an older one (or of a manifest without it: version 1).
# 2: documents start per slot (slot_start, Task 17), not per rep.
TASKS_GENERATOR = 2


@dataclass(frozen=True)
class Task:
    key: str
    model_id: str
    scenario: Scenario
    length: int
    depth_idx: int
    rep: int
    prompt: str
    prompt_tokens: int
    answer: str
    distractors: tuple[str, ...] = ()


def task_key(model_id: str, scenario: Scenario, length: int, depth_idx: int, rep: int) -> str:
    return f"{model_id}|{Scenario(scenario).value}|{length}|{depth_idx}|{rep}"


def make_prompt(document: str, question: str, tok: Tokenizer) -> str:
    return tok.apply_template(f"{document}\n\n{question} {ANSWER_INSTRUCTION}")


def _fit_prompt(build_body: BodyBuilder, question: str, length: int,
                tok: Tokenizer) -> tuple[str, int, tuple[str, ...]]:
    """Prompt of about `length` tokens around `build_body(body_tokens)`, a call to
    a public S4/S6/S7/S7h/S8 document builder.

    The body target starts at `length` minus the empty prompt's tokens and is
    corrected after each full measure (at most `_MAX_MEASURES`), so the document
    in the prompt is exactly the public builder's output for the final body
    target. Returns (prompt, its token count, distractors)."""
    body = length - len(tok.tokenize(make_prompt("", question, tok)))
    for _ in range(_MAX_MEASURES):
        doc, distractors = build_body(body)
        prompt = make_prompt(doc, question, tok)
        n = len(tok.tokenize(prompt))
        if abs(length - n) <= _CLOSE_ENOUGH:
            break
        body += length - n
    return prompt, n, distractors


def _refit_log_prompt(build_body: BodyBuilder, sentence: str, question: str, length: int,
                      tok: Tokenizer) -> tuple[str, int]:
    """S6 only, for a slot whose _fit_prompt prompt misses `length` by more than
    PROMPT_TOLERANCE (docs/posthoc_plan.md, 5차 실험, 실행 전 수정 2026-11-24): the log
    builder cuts its last line by an estimate from the line's word count, which can miss by
    tens of tokens when a word is token-dense (Gemma, one slot of the real OpenSSH log).

    1. The builder's document for the body target (length minus the empty prompt's tokens)
       plus 0, 32, 64, 128, ... tokens: the first whose prompt has at least `length` tokens.
    2. Its edge line cut by counted prompt tokens: the last line (its start kept), or the
       first line (its end kept) when the line holding `sentence` (the inserted line) is
       last; at the character whose prompt is nearest `length`, the shorter on a tie. An
       edge line whose removal still leaves the prompt longer than `length` goes whole, and
       the next edge line is cut instead. The inserted line is never cut (ValueError).

    Returns (prompt, its token count); build_tasks still checks the tolerance."""
    def measure(doc: str) -> int:
        return len(tok.tokenize(make_prompt(doc, question, tok)))

    base = length - measure("")
    extra = 0
    while True:
        doc, _ = build_body(base + extra)
        if measure(doc) >= length:
            break
        if extra > length:
            raise ValueError(f"the S6 document does not reach {length} prompt tokens")
        extra = 2 * extra if extra else 32
    lines = doc.split("\n")
    at = next(i for i, line in enumerate(lines) if sentence in line)
    from_end = at != len(lines) - 1
    while True:
        j = len(lines) - 1 if from_end else 0
        if j == at:
            raise ValueError("the S6 document cannot fit without cutting its inserted line")
        line = lines[j]
        rest = lines[:j] if from_end else lines[1:]

        def doc_of(chars: int, line: str = line, rest: list[str] = rest) -> str:
            if not chars:
                return "\n".join(rest)
            part = line[:chars] if from_end else line[len(line) - chars:]
            return "\n".join([*rest, part] if from_end else [part, *rest])

        lo, lo_n = 0, measure(doc_of(0))
        if lo_n > length:          # the whole line can go and the prompt is still too long
            lines = rest
            at -= 0 if from_end else 1
            continue
        hi, hi_n = len(line), measure(doc_of(len(line)))   # >= length (step 1, or lo_n above)
        while hi - lo > 1:         # bisection: lo_n <= length <= hi_n
            mid = (lo + hi) // 2
            m = measure(doc_of(mid))
            if m <= length:
                lo, lo_n = mid, m
            else:
                hi, hi_n = mid, m
        chars = hi if hi_n - length < length - lo_n else lo
        final = doc_of(chars)
        return make_prompt(final, question, tok), measure(final)


def _body_builder(sc: Scenario, n: Needle, depth: float, start: int, tok: Tokenizer,
                  essays: list[str], essay_hay: Haystack, log_lines: list[str] | None,
                  log_hay: Haystack | None, seed: int = SEED,
                  s7_target: Needle | None = None, sysmon: SysmonLog | None = None,
                  s8_target: S8Target | None = None,
                  line_counts: dict[str, int] | None = None) -> BodyBuilder:
    """`start`: first essay (S4, S7, S7h) or non-blank log line (S6) of the document (S8: not
    used); `s7_target`: for S7h, the S7 target of the slot (ValueError without it); `sysmon`,
    `s8_target`: for S8, the log and the slot's answer line (ValueError without them), and
    `line_counts` the log's line token counts (sysmon.build_sysmon_document's cache)."""
    if sc is Scenario.S7H and s7_target is None:
        raise ValueError("an S7h document needs s7_target (the S7 target of its slot)")
    if sc is Scenario.S8:
        if sysmon is None or s8_target is None:
            raise ValueError("an S8 document needs sysmon and s8_target (its slot's answer line)")
        counts = {} if line_counts is None else line_counts
        return lambda body: build_sysmon_document(sysmon, s8_target, body, depth, tok, counts)
    if sc is Scenario.S4:
        return lambda body: build_lookalike_document(essays, n, body, depth, start, tok,
                                                     seed=seed, hay=essay_hay)
    if sc is Scenario.S7:
        return lambda body: build_multikey_document(essays, n, body, depth, start, tok,
                                                    seed=seed, hay=essay_hay)
    if sc is Scenario.S7H:
        return lambda body: build_multikey_hash_document(essays, n, s7_target, body, depth,
                                                         start, tok, seed=seed, hay=essay_hay)
    return lambda body: (build_log_document(log_lines, n.sentence, body, depth, start, tok,
                                            hay=log_hay), ())


def _needle(scenario: Scenario, depth_idx: int, rep: int, tok: Tokenizer,
            used: LogUsage | None, seed: int = SEED, sysmon: SysmonLog | None = None) -> Needle:
    if scenario is Scenario.S8:
        return make_s8_needle(sysmon, depth_idx, rep)
    if scenario is Scenario.S3C:
        # control for S3: phrase with as many tokens as the S3 hash of the same slot
        target = len(tok.tokenize(make_needle(Scenario.S3, depth_idx, rep, seed=seed).value))
        return make_phrase_needle(target, tok, depth_idx, rep, seed=seed)
    if scenario is Scenario.S4:
        return make_lookalike_needle(depth_idx, rep, seed=seed)
    if scenario is Scenario.S6:
        return make_log_needle(depth_idx, rep, seed=seed, used=used)
    return make_needle(scenario, depth_idx, rep, seed=seed)


def build_tasks(model_id: str, scenarios: tuple[Scenario, ...], essays: list[str],
                tok: Tokenizer, lengths: tuple[int, ...] = LENGTHS,
                reps: int = REPS, log_lines: list[str] | None = None,
                seed: int = SEED, doc_shift: int = 0,
                sysmon: SysmonLog | None = None,
                on_refit: Callable[[str], None] | None = None) -> list[Task]:
    """Tasks for every (scenario, length, depth, rep); each prompt has `length`
    tokens within ±PROMPT_TOLERANCE.

    S4 documents come from `build_lookalike_document`, S7 documents (the S2-format
    target `make_needle(S7, ...)` and 7 distractors) from `build_multikey_document` and S7h
    documents (S7's with 32-hex values: `make_needle(S7h, ...)` and the slot's S7 target)
    from `build_multikey_hash_document` (distractor values go to `Task.distractors`), S6
    documents from `build_log_document` over `log_lines` (required then; scanned once for
    users/IPs to avoid). The document of slot (d, r) starts at essay
    `(slot_start(d, r, len(essays)) + doc_shift) % len(essays)` (S1, S2, S3, S3c, S4, S7,
    S7h) or at non-blank log line `slot_start(d, r, non-blank lines)` (S6: `doc_shift` does
    not move it), at every length. An S6 slot whose prompt misses the tolerance after
    _fit_prompt is fitted again by _refit_log_prompt (an edge line cut by counted tokens;
    docs/posthoc_plan.md, 5차 실험), and `on_refit`, if given, gets its task key; every other
    S6 task is _fit_prompt's, as before.

    S8 (post-hoc batch 5) needs `sysmon` (sysmon.load_sysmon of the pinned Sysmon CSV): the
    slot's answer line `s8_slot_target(sysmon, d, r)` (`make_s8_needle`), its document from
    `build_sysmon_document` (one line token cache for the scenario), `Task.answer` the line's
    SHA256 in lowercase and `Task.distractors` the document's other SHA256 values. S8 uses
    neither `seed` nor `doc_shift` nor slot_start.

    `seed` goes to every needle maker (and the S4, S7, S7h distractors); `seed=SEED, doc_shift=0`
    (the defaults) build the registered tasks. A replication task set changes them
    (in its own --tasks-dir); `Task.rep` stays 0..reps-1 either way."""
    scenarios = tuple(Scenario(s) for s in scenarios)
    if Scenario.S6 in scenarios and log_lines is None:
        raise ValueError("S6 tasks need log_lines")
    if Scenario.S8 in scenarios and sysmon is None:
        raise ValueError("S8 tasks need sysmon")
    essay_hay = Haystack(essays, tok)
    tasks: list[Task] = []
    for sc in scenarios:
        is_log = sc is Scenario.S6
        used = scan_log(log_lines) if is_log else None
        log_hay = Haystack.from_lines(log_lines, tok) if is_log else None
        n_sources = len((log_hay if is_log else essay_hay).sources)
        shift = 0 if is_log else doc_shift
        needles = {(d, r): _needle(sc, d, r, tok, used, seed, sysmon)
                   for d in range(len(DEPTHS)) for r in range(reps)}
        # S7h: the S7 target of each slot gives its document's distractor keys
        s7_targets = ({slot: make_needle(Scenario.S7, *slot, seed=seed) for slot in needles}
                      if sc is Scenario.S7H else {})
        # S8: each slot's answer line, and the log's line token counts for all its documents
        s8_targets = ({slot: s8_slot_target(sysmon, *slot) for slot in needles}
                      if sc is Scenario.S8 else {})
        line_counts: dict[str, int] = {}
        for length in lengths:
            for d, depth in enumerate(DEPTHS):
                for r in range(reps):
                    n = needles[d, r]
                    start = slot_start(d, r, n_sources)
                    if shift:
                        start = (start + shift) % n_sources
                    if sc in _BODY_BUILT:
                        build_body = _body_builder(sc, n, depth, start, tok, essays,
                                                   essay_hay, log_lines, log_hay, seed,
                                                   s7_targets.get((d, r)), sysmon,
                                                   s8_targets.get((d, r)), line_counts)
                        prompt, n_tokens, distractors = _fit_prompt(
                            build_body, n.question, length, tok)
                        if is_log and abs(n_tokens - length) > PROMPT_TOLERANCE:
                            prompt, n_tokens = _refit_log_prompt(
                                build_body, n.sentence, n.question, length, tok)
                            if on_refit is not None:
                                on_refit(task_key(model_id, sc, length, d, r))
                    else:
                        distractors = ()
                        prompt, n_tokens = essay_hay.build(
                            n.sentence, length, depth, start,
                            wrap=lambda doc, q=n.question: make_prompt(doc, q, tok))
                    if abs(n_tokens - length) > PROMPT_TOLERANCE:
                        raise ValueError(
                            f"prompt for {task_key(model_id, sc, length, d, r)} has "
                            f"{n_tokens} tokens, outside {length}±{PROMPT_TOLERANCE}")
                    tasks.append(Task(task_key(model_id, sc, length, d, r), model_id, sc,
                                      length, d, r, prompt, n_tokens, n.value,
                                      distractors))
    return tasks


def _to_json(t: Task) -> str:
    d = dataclasses.asdict(t)
    d["scenario"] = t.scenario.value
    d["distractors"] = list(t.distractors)
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def write_tasks(tasks: list[Task], path: Path) -> str:
    """Write one JSON object per line; returns the sha256 hex of the file bytes."""
    data = "".join(_to_json(t) + "\n" for t in tasks).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_tasks(path: Path) -> list[Task]:
    tasks = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            d["scenario"] = Scenario(d["scenario"])
            d["distractors"] = tuple(d["distractors"])
            tasks.append(Task(**d))
    return tasks
