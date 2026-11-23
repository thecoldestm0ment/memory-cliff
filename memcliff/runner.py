"""Send tasks to a running llama-server, validate responses, record results, resume.

One request at a time, greedy decoding, prompt cache off (design 6-3); each trial is
one JSON line in the output file, flushed and fsynced right away, so an interrupted
run resumes by skipping the trials already recorded. Each record holds `n_predict`, the
generation cap of its request (config.n_predict_for: 64, S8 160); records written before
that key existed (post-hoc batches 1-4) lack it and are read and resumed as before.

Response shape at the pinned tag (b12342, see tests/fixtures/completion_response.json):
`content`, `truncated`, `tokens_evaluated`, `timings.{prompt,predicted}_per_second`,
and `completion_probabilities[i].top_logprobs[j].{token, logprob}`. That version
reports natural-log probabilities, so `top2` stores exp(logprob). A `top_probs`/`prob`
shape (post-sampling probabilities) is accepted as is.

Every record has `failure`: None (valid), "invalid" (the server answered but the
trial is unusable: truncated or token-count mismatch) or "request" (exception,
non-2xx status, or a body that is not a JSON object). A record with a failure has
`valid=False`, and analysis drops both kinds via `valid=False`.
On resume, "invalid" trials count as done and are not retried; "request" failures
are temporary (e.g. a server crash) and are retried, so the file can hold several
records for one trial key: the last one is the result.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

from memcliff.config import N_PROBS, SEED, KVSpec, n_predict_for, trial_key
from memcliff.server import LOCAL_HTTP
from memcliff.tasks import Task

TOKEN_TOLERANCE = 2      # allowed |tokens_evaluated - prompt_tokens|
REQUEST_TIMEOUT_S = 1800.0  # one /completion of a task (also the memory curve's long request)
MAX_REQUEST_FAILURES = 3  # consecutive request failures before RunAborted
FAILURE_INVALID = "invalid"
FAILURE_REQUEST = "request"


class InvalidResponse(ValueError):
    """The server answered but the trial cannot be used (truncated, token mismatch)."""


class RunAborted(RuntimeError):
    """Too many consecutive request failures; the condition should be stopped."""


@dataclass(frozen=True)
class RunSummary:
    done: int      # trials processed in this invocation, invalid ones included
    skipped: int   # trials already recorded before this invocation
    invalid: int   # trials of this invocation recorded with valid=False


@dataclass
class AnswerRecord:
    trial: str
    task_key: str
    combo: str
    kv: str
    model_id: str
    scenario: str
    length: int
    depth_idx: int
    rep: int
    output: str | None
    tokens_evaluated: int | None
    truncated: bool | None
    prompt_per_second: float | None
    predicted_per_second: float | None
    top2: list   # per generated token: [[token1, p1], [token2, p2]]
    valid: bool
    failure: str | None  # None, FAILURE_INVALID or FAILURE_REQUEST
    error: str | None
    ts: str
    n_predict: int   # the request's generation cap (build_payload)


def build_payload(task: Task) -> dict:
    return {
        "prompt": task.prompt,
        "n_predict": n_predict_for(task.scenario),
        "temperature": 0.0,
        "top_k": 1,
        "seed": SEED,
        "n_probs": N_PROBS,
        "cache_prompt": False,
        "stream": False,
    }


def validate_response(resp: dict, task: Task) -> None:
    if resp.get("truncated"):
        raise InvalidResponse(f"truncated response for {task.key}")
    n = resp.get("tokens_evaluated")
    if not isinstance(n, int):
        raise InvalidResponse(f"no tokens_evaluated in response for {task.key}")
    if abs(n - task.prompt_tokens) > TOKEN_TOLERANCE:
        raise InvalidResponse(f"tokens_evaluated {n} != prompt_tokens {task.prompt_tokens} "
                              f"(±{TOKEN_TOLERANCE}) for {task.key}")


def extract_top2(resp: dict) -> list:
    """[[token, prob], [token, prob]] for each generated token (fewer if the server
    returned fewer candidates)."""
    out = []
    for step in resp.get("completion_probabilities") or []:
        if "top_logprobs" in step:
            cands = [[c["token"], math.exp(c["logprob"])] for c in step["top_logprobs"]]
        else:
            cands = [[c["token"], c["prob"]] for c in step.get("top_probs", [])]
        out.append(cands[:N_PROBS])
    return out


# JSON allows these raw inside strings and json.dumps(ensure_ascii=False) keeps them, but
# str.splitlines() splits on them: escaped, one record always reads back as one line
_LINE_BREAKS = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def record_line(obj: dict) -> str:
    """One JSON-lines record: `obj` as JSON (non-ASCII kept) with U+0085, U+2028 and U+2029
    escaped, then "\\n"."""
    text = json.dumps(obj, ensure_ascii=False)
    for raw, escaped in _LINE_BREAKS.items():
        text = text.replace(raw, escaped)
    return text + "\n"


def completed_keys(path: Path) -> set[str]:
    """Trial keys already settled: valid or invalid records, not request failures
    (those are retried). A last line without its newline is unfinished even when it
    holds a whole record (a write cut off by an interruption): run_condition drops it
    before resuming, so it does not count here either, and the CLI's count of pending
    trials agrees with the runner. An unreadable last line is ignored; an unreadable
    earlier line is an error."""
    path = Path(path)
    if not path.exists():
        return set()
    # records end with "\n" (record_line); the piece after the last "\n" is "" or unfinished
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    keys = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            key = rec["trial"]
        except (json.JSONDecodeError, KeyError, TypeError):
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}: unreadable record on line {i + 1}") from None
        if rec.get("failure") != FAILURE_REQUEST:
            keys.add(key)
    return keys


def _drop_partial_tail(path: Path) -> None:
    """Cut a trailing line without newline so appended records start on a fresh line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _record(task: Task, combo_id: str, kv: KVSpec, resp: dict | None,
            failure: str | None, error: str | None) -> AnswerRecord:
    resp = resp or {}
    timings = resp.get("timings") or {}
    return AnswerRecord(
        trial=trial_key(combo_id, kv.label, task.scenario, task.length, task.depth_idx,
                        task.rep),
        task_key=task.key,
        combo=combo_id,
        kv=kv.label,
        model_id=task.model_id,
        scenario=task.scenario.value,
        length=task.length,
        depth_idx=task.depth_idx,
        rep=task.rep,
        output=resp.get("content"),
        tokens_evaluated=resp.get("tokens_evaluated"),
        truncated=resp.get("truncated"),
        prompt_per_second=timings.get("prompt_per_second"),
        predicted_per_second=timings.get("predicted_per_second"),
        top2=extract_top2(resp),
        valid=failure is None,
        failure=failure,
        error=error,
        ts=_now(),
        n_predict=n_predict_for(task.scenario),
    )


def run_condition(base_url: str, tasks: list[Task], combo_id: str, kv: KVSpec,
                  out_path: Path, post=LOCAL_HTTP.post, timeout_s: float = REQUEST_TIMEOUT_S,
                  after_first: Callable[[], None] | None = None,
                  stamp: dict | None = None) -> RunSummary:
    """Run every task not yet recorded in `out_path`, one request at a time (`post`: the
    proxy-free server.LOCAL_HTTP; `timeout_s` per request, cli --request-timeout).

    Request failures (exception, non-2xx, a body that is not a JSON object) and invalid
    responses are recorded with valid=False; on resume only request failures are retried.
    A last line without its newline (a write cut off by an interruption) is removed
    before the recorded keys are read, so that trial runs again.
    MAX_REQUEST_FAILURES request failures in a row raise RunAborted. `after_first`
    runs once, right after the first successful (2xx, JSON) response of this
    invocation and before its record is written; its exceptions propagate.
    `stamp` (e.g. {"ctx": 131072, "repo_commit": "7ce3fee"}) is added to every record written
    by this call; its keys must not be AnswerRecord fields."""
    stamp = dict(stamp or {})
    clash = set(stamp) & {f.name for f in fields(AnswerRecord)}
    if clash:
        raise ValueError(f"stamp keys {sorted(clash)} would replace record fields")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _drop_partial_tail(out_path)    # first: a cut-off record must not count as done
    done_keys = completed_keys(out_path)
    url = base_url.rstrip("/") + "/completion"
    done = skipped = invalid = failures = 0
    hook_pending = after_first is not None
    with out_path.open("a", encoding="utf-8") as f:
        for task in tasks:
            key = trial_key(combo_id, kv.label, task.scenario, task.length, task.depth_idx,
                            task.rep)
            if key in done_keys:
                skipped += 1
                continue
            resp: dict | None = None
            failure: str | None = None
            error: str | None = None
            try:
                r = post(url, json=build_payload(task), timeout=timeout_s)
                r.raise_for_status()
                resp = r.json()
                if not isinstance(resp, dict):
                    raise ValueError(f"response body is not a JSON object "
                                     f"({type(resp).__name__})")
            except (requests.RequestException, ValueError) as e:
                resp, failure, error = None, FAILURE_REQUEST, f"request failed: {e}"
            if resp is not None:
                if hook_pending:
                    hook_pending = False
                    after_first()
                try:
                    validate_response(resp, task)
                except InvalidResponse as e:
                    failure, error = FAILURE_INVALID, str(e)
            rec = _record(task, combo_id, kv, resp, failure, error)
            f.write(record_line({**asdict(rec), **stamp}))
            f.flush()
            os.fsync(f.fileno())    # on disk before the next trial (power loss, kill -9)
            done_keys.add(key)
            done += 1
            invalid += not rec.valid
            failures = failures + 1 if failure == FAILURE_REQUEST else 0
            if failures >= MAX_REQUEST_FAILURES:
                raise RunAborted(f"{failures} request failures in a row; last: {error}")
    return RunSummary(done=done, skipped=skipped, invalid=invalid)
