"""Experiment tasks: one prompt (document + question) per grid cell.

Tasks are built once per model and replayed unchanged under every KV condition.
The needle of a cell depends only on (scenario, depth_idx, rep), so it is the
same at every length ("same board" principle).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from memcliff.config import DEPTHS, LENGTHS, REPS, Scenario
from memcliff.haystack import Haystack
from memcliff.needles import Needle, make_needle, make_phrase_needle
from memcliff.special_docs import lookalike_distractors, make_log_needle, make_lookalike_needle
from memcliff.tokenizer import Tokenizer

PROMPT_TOLERANCE = 16
ANSWER_INSTRUCTION = "Answer with the exact value only."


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


def _needle(scenario: Scenario, depth_idx: int, rep: int, tok: Tokenizer,
            log_lines: list[str] | None) -> Needle:
    if scenario is Scenario.S3C:
        # control for S3: phrase with as many tokens as the S3 hash of the same slot
        target = len(tok.tokenize(make_needle(Scenario.S3, depth_idx, rep).value))
        return make_phrase_needle(target, tok, depth_idx, rep)
    if scenario is Scenario.S4:
        return make_lookalike_needle(depth_idx, rep)
    if scenario is Scenario.S6:
        return make_log_needle(depth_idx, rep, log_lines=log_lines)
    return make_needle(scenario, depth_idx, rep)


def build_tasks(model_id: str, scenarios: tuple[Scenario, ...], essays: list[str],
                tok: Tokenizer, lengths: tuple[int, ...] = LENGTHS,
                reps: int = REPS, log_lines: list[str] | None = None) -> list[Task]:
    """Tasks for every (scenario, length, depth, rep); each prompt has `length`
    tokens within ±PROMPT_TOLERANCE.

    S4 documents are essays with look-alike distractors (their values go to
    `Task.distractors`); S6 documents are built from `log_lines`, required then."""
    scenarios = tuple(Scenario(s) for s in scenarios)
    if Scenario.S6 in scenarios and log_lines is None:
        raise ValueError("S6 tasks need log_lines")
    essay_hay = Haystack(essays, tok)
    tasks: list[Task] = []
    for sc in scenarios:
        hay = Haystack.from_lines(log_lines, tok) if sc is Scenario.S6 else essay_hay
        needles = {(d, r): _needle(sc, d, r, tok, log_lines)
                   for d in range(len(DEPTHS)) for r in range(reps)}
        for length in lengths:
            for d, depth in enumerate(DEPTHS):
                for r in range(reps):
                    n = needles[d, r]
                    extra, distractors = (lookalike_distractors(n, length)
                                          if sc is Scenario.S4 else ((), ()))
                    prompt, n_tokens = hay.build(
                        n.sentence, length, depth, r,
                        wrap=lambda doc, q=n.question: make_prompt(doc, q, tok),
                        extra=extra)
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
