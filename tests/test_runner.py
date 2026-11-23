import json
import math
from pathlib import Path

import pytest
import requests

from memcliff.config import KVSpec, Scenario, trial_key
from memcliff.runner import (
    InvalidResponse, RunAborted, build_payload, completed_keys, extract_top2,
    run_condition, validate_response,
)
from memcliff.tasks import Task

FIXTURE = Path(__file__).parent / "fixtures" / "completion_response.json"


def _task(rep: int, prompt_tokens: int = 55) -> Task:
    return Task(key=f"m|S1|2048|0|{rep}", model_id="m", scenario=Scenario.S1, length=2048,
                depth_idx=0, rep=rep, prompt=f"prompt {rep}", prompt_tokens=prompt_tokens,
                answer="4417")


TASK = _task(0)
T1 = _task(1)
T2 = _task(2)
KV = KVSpec("f16", "f16")


class FakeResponse:
    def __init__(self, body: dict, status: int = 200):
        self._body = body
        self.status_code = status

    def raise_for_status(self) -> None:
        if not 200 <= self.status_code < 300:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self) -> dict:
        return self._body


def _real() -> dict:
    return json.loads(FIXTURE.read_text())


def fake_post(url, json=None, timeout=None):
    body = _real()
    if json["prompt"] == T2.prompt:
        body["truncated"] = True
    return FakeResponse(body)


def _lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()]


def test_payload_disables_cache_and_randomness():
    p = build_payload(TASK)
    assert p["cache_prompt"] is False and p["temperature"] == 0.0 and p["top_k"] == 1 and p["n_probs"] == 2


def test_payload_full_shape():
    assert build_payload(TASK) == {"prompt": TASK.prompt, "n_predict": 64, "temperature": 0.0,
                                   "top_k": 1, "seed": 20261208, "n_probs": 2,
                                   "cache_prompt": False, "stream": False}


def _scenario_task(scenario: Scenario) -> Task:
    return Task(key=f"m|{scenario.value}|2048|0|0", model_id="m", scenario=scenario,
                length=2048, depth_idx=0, rep=0, prompt=f"prompt {scenario.value}",
                prompt_tokens=55, answer="4417")


def test_payload_n_predict_per_scenario():
    # docs/posthoc_plan.md (5차, 답 길이): S8 160, every other scenario 64 as before
    for sc in Scenario:
        want = 160 if sc == Scenario.S8 else 64
        assert build_payload(_scenario_task(sc))["n_predict"] == want, sc
    p = build_payload(_scenario_task(Scenario.S8))
    assert p == {**build_payload(TASK), "prompt": p["prompt"], "n_predict": 160}


def test_record_holds_the_request_n_predict(tmp_path):
    out = tmp_path / "a.jsonl"
    tasks = [_scenario_task(Scenario.S3), _scenario_task(Scenario.S8)]
    run_condition("http://x", tasks, "C1", KV, out, post=lambda url, json=None, timeout=None:
                  FakeResponse(_real()))
    assert [(r["scenario"], r["n_predict"]) for r in _lines(out)] == [("S3", 64), ("S8", 160)]
    # also on a request failure (no response): the cap the request asked for
    run_condition("http://x", [_scenario_task(Scenario.S6)], "C1", KV, out,
                  post=lambda url, json=None, timeout=None: FakeResponse({}, status=500))
    assert _lines(out)[-1]["n_predict"] == 64 and _lines(out)[-1]["failure"] == "request"
    # a stamp may not replace it
    with pytest.raises(ValueError, match="n_predict"):
        run_condition("http://x", tasks, "C1", KV, tmp_path / "b.jsonl", post=fake_post,
                      stamp={"n_predict": 1})


def test_resume_from_records_without_n_predict(tmp_path):
    # records written before batch 5 have no n_predict key: they are read as before, their
    # trials count as done, and only the missing trials run (with the key)
    out = tmp_path / "a.jsonl"
    run_condition("http://x", [T1], "C1", KV, out, post=fake_post)
    old = _lines(out)[0]
    del old["n_predict"]
    out.write_text(json.dumps(old) + "\n")
    assert completed_keys(out) == {old["trial"]}
    s = run_condition("http://x", [T1, T2], "C1", KV, out, post=fake_post)
    assert (s.done, s.skipped) == (1, 1)
    recs = _lines(out)
    assert "n_predict" not in recs[0] and recs[0] == old
    assert recs[1]["rep"] == 2 and recs[1]["n_predict"] == 64


def test_truncated_response_is_rejected():
    with pytest.raises(InvalidResponse):
        validate_response({"truncated": True, "tokens_evaluated": TASK.prompt_tokens}, TASK)


def test_token_count_mismatch_is_rejected():
    with pytest.raises(InvalidResponse):
        validate_response({"truncated": False, "tokens_evaluated": TASK.prompt_tokens - 500}, TASK)


def test_token_count_within_tolerance_is_accepted():
    validate_response({"truncated": False, "tokens_evaluated": TASK.prompt_tokens + 2}, TASK)
    with pytest.raises(InvalidResponse):
        validate_response({"truncated": False, "tokens_evaluated": TASK.prompt_tokens + 3}, TASK)


def test_real_fixture_is_valid():
    validate_response(_real(), TASK)


def test_top2_from_real_fixture_converts_logprobs():
    data = _real()
    top2 = extract_top2(data)
    assert len(top2) == len(data["completion_probabilities"])
    (t1, p1), (t2, p2) = top2[0]
    first = data["completion_probabilities"][0]["top_logprobs"]
    assert (t1, t2) == (first[0]["token"], first[1]["token"]) == ("4", "The")
    assert p1 == pytest.approx(math.exp(first[0]["logprob"]))
    assert p2 == pytest.approx(math.exp(first[1]["logprob"]))
    assert 0 < p2 < p1 <= 1


def test_top2_accepts_prob_shape():
    data = {"completion_probabilities": [
        {"top_probs": [{"token": "a", "prob": 0.9}, {"token": "b", "prob": 0.1}]}]}
    assert extract_top2(data) == [[["a", 0.9], ["b", 0.1]]]


def test_resume_ignores_partial_last_line(tmp_path):
    out = tmp_path / "a.jsonl"
    out.write_text(json.dumps({"trial": "k1", "valid": True}) + "\n" + '{"trial": "k2", "va')
    assert completed_keys(out) == {"k1"}


def test_newline_less_last_line_is_not_completed(tmp_path):
    # a whole record cut off before its newline is unfinished, as run_condition treats it
    # (it drops that line before reading the keys), so the CLI's count of pending trials agrees
    p = tmp_path / "a.jsonl"
    p.write_text(json.dumps({"trial": "A", "failure": None}) + "\n"
                 + json.dumps({"trial": "B", "failure": None}))
    assert completed_keys(p) == {"A"}
    p.write_text(json.dumps({"trial": "A", "failure": None}))
    assert completed_keys(p) == set()
    p.write_text(json.dumps({"trial": "A", "failure": None}) + "\n")
    assert completed_keys(p) == {"A"}


def test_line_separators_in_an_answer_stay_inside_one_record(tmp_path):
    # json.dumps(ensure_ascii=False) keeps U+0085, U+2028 and U+2029 raw, and str.splitlines()
    # (every JSON-lines reader) splits on them: a model answer holding one must not split its
    # record, or the next resume stops on an "unreadable record" in the middle of the file
    out = tmp_path / "a.jsonl"
    weird = "4417\u2028\x85\u2029"

    def post(url, json=None, timeout=None):
        body = _real()
        if json["prompt"] == T1.prompt:
            body["content"] = weird
        return FakeResponse(body)

    run_condition("http://x", [T1, T2], "C1", KV, out, post=post)
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert _lines(out)[0]["output"] == weird
    assert len(completed_keys(out)) == 2
    # a file written before (raw separators inside a record) is still read by its newlines
    out.write_text(json.dumps({"trial": "A", "output": weird}, ensure_ascii=False) + "\n"
                   + json.dumps({"trial": "B"}) + "\n", encoding="utf-8")
    assert completed_keys(out) == {"A", "B"}


def test_completed_keys_missing_file(tmp_path):
    assert completed_keys(tmp_path / "none.jsonl") == set()


def test_run_condition_skips_done_and_records_invalid(tmp_path):
    s = run_condition("http://x", [T1, T2], "C1", KVSpec("f16", "f16"), tmp_path / "a.jsonl",
                      post=fake_post)
    assert (s.done, s.invalid) == (2, 1)
    s2 = run_condition("http://x", [T1, T2], "C1", KVSpec("f16", "f16"), tmp_path / "a.jsonl",
                       post=fake_post)
    assert s2.skipped == 2


def test_record_fields(tmp_path):
    out = tmp_path / "a.jsonl"
    run_condition("http://x", [T1, T2], "C1", KV, out, post=fake_post)
    r1, r2 = _lines(out)
    assert r1["trial"] == trial_key("C1", "f16-f16", Scenario.S1, 2048, 0, 1)
    assert r1["task_key"] == T1.key
    assert (r1["combo"], r1["kv"], r1["model_id"]) == ("C1", "f16-f16", "m")
    assert (r1["scenario"], r1["length"], r1["depth_idx"], r1["rep"]) == ("S1", 2048, 0, 1)
    assert r1["output"] == "4417" and r1["tokens_evaluated"] == 55 and r1["truncated"] is False
    assert r1["prompt_per_second"] > 0 and r1["predicted_per_second"] > 0
    assert r1["top2"][0][0][0] == "4"
    assert r1["valid"] is True and r1["error"] is None and r1["ts"]
    assert r2["valid"] is False and "truncat" in r2["error"]


def test_partial_last_line_trial_reruns(tmp_path):
    out = tmp_path / "a.jsonl"
    run_condition("http://x", [T1], "C1", KV, out, post=fake_post)
    with out.open("a") as f:
        f.write('{"trial": "' + trial_key("C1", "f16-f16", Scenario.S1, 2048, 0, 2) + '", "va')
    s = run_condition("http://x", [T1, T2], "C1", KV, out, post=fake_post)
    assert (s.done, s.skipped) == (1, 1)
    assert [r["rep"] for r in _lines(out)] == [1, 2]  # partial line replaced, file clean


def test_completed_keys_rejects_corrupt_middle_line(tmp_path):
    out = tmp_path / "a.jsonl"
    out.write_text('{"trial": "k1"}\n{bad\n{"trial": "k2"}\n')
    with pytest.raises(ValueError):
        completed_keys(out)


def test_posts_to_completion_with_timeout(tmp_path):
    calls = []

    def post(url, json=None, timeout=None):
        calls.append((url, timeout))
        return FakeResponse(_real())

    run_condition("http://x/", [T1], "C1", KV, tmp_path / "a.jsonl", post=post, timeout_s=12.5)
    assert calls == [("http://x/completion", 12.5)]


def test_after_first_called_once_before_first_record(tmp_path):
    out = tmp_path / "a.jsonl"
    seen = []

    def hook():
        seen.append(out.read_text() if out.exists() else "")

    run_condition("http://x", [T1, T2], "C1", KV, out, post=fake_post, after_first=hook)
    assert seen == [""]


def test_after_first_exception_propagates_without_record(tmp_path):
    out = tmp_path / "a.jsonl"

    class Boom(RuntimeError):
        pass

    def hook():
        raise Boom("fallback")

    with pytest.raises(Boom):
        run_condition("http://x", [T1, T2], "C1", KV, out, post=fake_post, after_first=hook)
    assert completed_keys(out) == set()


def test_after_first_not_called_when_all_skipped(tmp_path):
    out = tmp_path / "a.jsonl"
    run_condition("http://x", [T1], "C1", KV, out, post=fake_post)
    calls = []
    run_condition("http://x", [T1], "C1", KV, out, post=fake_post,
                  after_first=lambda: calls.append(1))
    assert calls == []


def test_request_failures_recorded_and_three_in_a_row_abort(tmp_path):
    out = tmp_path / "a.jsonl"
    tasks = [_task(r) for r in range(5)]

    def post(url, json=None, timeout=None):
        if json["prompt"] == tasks[0].prompt:
            return FakeResponse({}, status=500)
        if json["prompt"] == tasks[1].prompt:
            return FakeResponse(_real())  # success resets the streak
        raise requests.ConnectionError("down")

    with pytest.raises(RunAborted):
        run_condition("http://x", tasks, "C1", KV, out, post=post)
    recs = _lines(out)
    assert [r["valid"] for r in recs] == [False, True, False, False, False]
    assert "500" in recs[0]["error"] and "down" in recs[2]["error"]
    assert recs[0]["output"] is None and recs[0]["top2"] == []


def test_invalid_responses_do_not_count_toward_abort(tmp_path):
    tasks = [_task(r) for r in range(4)]

    def post(url, json=None, timeout=None):
        body = _real()
        body["truncated"] = True
        return FakeResponse(body)

    s = run_condition("http://x", tasks, "C1", KV, tmp_path / "a.jsonl", post=post)
    assert (s.done, s.invalid, s.skipped) == (4, 4, 0)


def test_token_mismatch_recorded_invalid(tmp_path):
    out = tmp_path / "a.jsonl"
    bad = _task(1, prompt_tokens=500)
    s = run_condition("http://x", [bad], "C1", KV, out, post=fake_post)
    assert s.invalid == 1
    rec = _lines(out)[0]
    assert rec["valid"] is False and "tokens_evaluated" in rec["error"]
    assert rec["output"] == "4417"  # response fields kept for inspection


def test_failure_field_values(tmp_path):
    out = tmp_path / "a.jsonl"
    tasks = [T1, T2, _task(3)]

    def post(url, json=None, timeout=None):
        if json["prompt"] == tasks[2].prompt:
            raise requests.ConnectionError("down")
        return fake_post(url, json=json, timeout=timeout)

    run_condition("http://x", tasks, "C1", KV, out, post=post)
    assert [r["failure"] for r in _lines(out)] == [None, "invalid", "request"]


def test_request_failure_retried_on_resume_invalid_not(tmp_path):
    out = tmp_path / "a.jsonl"
    tasks = [T1, T2, _task(3)]  # T2 truncated (invalid), task 3 request failure

    def failing(url, json=None, timeout=None):
        if json["prompt"] == tasks[2].prompt:
            return FakeResponse({}, status=503)
        return fake_post(url, json=json, timeout=timeout)

    run_condition("http://x", tasks, "C1", KV, out, post=failing)
    assert completed_keys(out) == {trial_key("C1", "f16-f16", Scenario.S1, 2048, 0, r)
                                   for r in (1, 2)}
    sent = []

    def ok(url, json=None, timeout=None):
        sent.append(json["prompt"])
        return fake_post(url, json=json, timeout=timeout)

    s = run_condition("http://x", tasks, "C1", KV, out, post=ok)
    assert sent == [tasks[2].prompt]
    assert (s.done, s.skipped, s.invalid) == (1, 2, 0)
    last = _lines(out)[-1]
    assert last["rep"] == 3 and last["valid"] is True and last["failure"] is None
    assert len(completed_keys(out)) == 3


def test_aborted_trials_retried_on_resume(tmp_path):
    out = tmp_path / "a.jsonl"
    tasks = [_task(r) for r in range(4)]

    def down(url, json=None, timeout=None):
        raise requests.ConnectionError("down")

    with pytest.raises(RunAborted):
        run_condition("http://x", tasks, "C1", KV, out, post=down)
    assert completed_keys(out) == set()
    s = run_condition("http://x", tasks, "C1", KV, out, post=fake_post)
    assert (s.done, s.skipped) == (4, 0)


def test_after_first_stays_pending_after_failed_first_response(tmp_path):
    out = tmp_path / "a.jsonl"
    seen = []

    def post(url, json=None, timeout=None):
        if json["prompt"] == T1.prompt:
            return FakeResponse({}, status=500)
        return FakeResponse(_real())

    def hook():
        seen.append([r["rep"] for r in _lines(out)])

    run_condition("http://x", [T1, _task(3), _task(4)], "C1", KV, out, post=post,
                  after_first=hook)
    assert seen == [[1]]  # once, after the 500 record, before the second record
    assert [r["valid"] for r in _lines(out)] == [False, True, True]


def test_stamp_added_to_every_record(tmp_path):
    # the CLI stamps the server ctx so trials run under a reduced ctx stay identifiable
    out = tmp_path / "a.jsonl"
    tasks = [T1, T2, _task(3)]  # valid, invalid (truncated), request failure

    def post(url, json=None, timeout=None):
        if json["prompt"] == tasks[2].prompt:
            raise requests.ConnectionError("down")
        return fake_post(url, json=json, timeout=timeout)

    run_condition("http://x", tasks, "C1", KV, out, post=post, stamp={"ctx": 100352})
    recs = _lines(out)
    assert [r["failure"] for r in recs] == [None, "invalid", "request"]
    assert all(r["ctx"] == 100352 for r in recs)
    assert completed_keys(out) == {recs[0]["trial"], recs[1]["trial"]}


def test_complete_last_line_without_newline_is_redone(tmp_path):
    # a record written whole but cut off before its newline: dropped first, then run again
    # (reading the keys first would count it as done and then cut it away: lost)
    out = tmp_path / "a.jsonl"
    run_condition("http://x", [T1], "C1", KV, out, post=fake_post)
    out.write_text(out.read_text().rstrip("\n"))
    sent = []

    def post(url, json=None, timeout=None):
        sent.append(json["prompt"])
        return fake_post(url, json=json, timeout=timeout)

    s = run_condition("http://x", [T1, T2], "C1", KV, out, post=post)
    assert sent == [T1.prompt, T2.prompt] and (s.done, s.skipped) == (2, 0)
    assert [r["rep"] for r in _lines(out)] == [1, 2]


def test_every_record_is_fsynced(tmp_path, monkeypatch):
    from memcliff import runner
    synced = []
    monkeypatch.setattr(runner.os, "fsync", lambda fd: synced.append(fd))
    run_condition("http://x", [T1, T2, _task(3)], "C1", KV, tmp_path / "a.jsonl", post=fake_post)
    assert len(synced) == 3


@pytest.mark.parametrize("body", [[1, 2], "ok", 7, None])
def test_non_object_json_body_is_a_request_failure(tmp_path, body):
    out = tmp_path / "a.jsonl"
    hook = []
    s = run_condition("http://x", [T1], "C1", KV, out, post=lambda *a, **k: FakeResponse(body),
                      after_first=lambda: hook.append(1))
    (rec,) = _lines(out)
    assert rec["valid"] is False and rec["failure"] == "request"
    assert "not a JSON object" in rec["error"] and rec["output"] is None
    assert hook == [] and s.invalid == 1
    assert completed_keys(out) == set()      # retried on resume


def test_stamp_cannot_replace_record_fields(tmp_path):
    with pytest.raises(ValueError, match="trial"):
        run_condition("http://x", [T1], "C1", KV, tmp_path / "a.jsonl", post=fake_post,
                      stamp={"trial": "x"})
    assert not (tmp_path / "a.jsonl").exists()
