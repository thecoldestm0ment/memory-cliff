"""Tests for memcliff.ask and the ask command. No real llama-server: a fake /completion (the
runner tests' response shape) and the whitespace tokenizer of conftest stand in for it."""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import pytest
import requests

from memcliff import ask, cli, memory
from memcliff.ask import (
    AGREE, DIFFER, NO_ANSWER, ONE_PIECE, REGISTERED_FIX, SPLIT_MAX_TOKENS, SPLIT_NOTE,
    SPLIT_OVERLAP_TOKENS, AskError, guidance, splittable, split_document, split_verdict,
)
from memcliff.cli import main
from memcliff.config import COMBOS, CTX_SIZE, QWEN_CTX, ROTATION_OFF_VAR, Scenario
from memcliff.runner import REQUEST_TIMEOUT_S, build_payload, extract_top2
from memcliff.server import ServerFeatures, parse_server_log
from memcliff.tasks import ANSWER_INSTRUCTION, Task
from memcliff.verify import CHECK_KEYS, check, load_reliable_table

LLAMA = COMBOS["C1"].model
NO_FEATS = ServerFeatures(False, None)
URL = "http://127.0.0.1:9999"
QUESTION = "What is the access code for the old archive room?"
DOC = ("Some essay text about startups.\n"
       "The access code for the old archive room is 4817305.\n"
       "More text, and an address 192.0.2.155 in a log.\n"
       "The end.\n")
KV_LINE = ("I llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs), "
           "K ({k}):   24.00 MiB, V ({v}):   24.00 MiB\n")
SLOT_LINE = ("I srv    load_model: initializing, n_slots = 1, n_ctx_slot = {n}, "
             "kv_unified = 'false'\n")


@pytest.fixture(autouse=True)
def _home_machine(monkeypatch):
    """No nvidia-smi (as at home; the GPU server's real one lists 4 GPUs), rotation on."""
    monkeypatch.setattr(memory, "nvidia_smi_available", lambda: False)
    monkeypatch.delenv(ROTATION_OFF_VAR, raising=False)


class FakeResponse:
    def __init__(self, body: dict, status: int = 200):
        self._body = body
        self.status_code = status

    def raise_for_status(self) -> None:
        if not 200 <= self.status_code < 300:
            raise requests.HTTPError(f"{self.status_code} error")

    def json(self) -> dict:
        return self._body


def probs(*margins: float) -> list[dict]:
    """completion_probabilities with these per-token margins (top-1 - top-2), as logprobs."""
    return [{"top_logprobs": [{"token": "t", "logprob": math.log((1 + m) / 2)},
                              {"token": "u", "logprob": math.log((1 - m) / 2)}]}
            for m in margins]


class FakeLlama:
    """llama-server's /completion: answer(prompt) -> (content, margins); tokens_evaluated is
    the prompt's token count, as the server reports it."""

    def __init__(self, tok, answer):
        self.tok, self.answer = tok, answer
        self.calls: list[dict] = []
        self.tok_urls: list[str] = []

    def post(self, url, json=None, timeout=None):
        self.calls.append({"url": url, "json": json, "timeout": timeout})
        content, margins = self.answer(json["prompt"])
        return FakeResponse({"content": content, "truncated": False,
                             "tokens_evaluated": len(self.tok.tokenize(json["prompt"])),
                             "completion_probabilities": probs(*margins)})


@pytest.fixture
def llama(monkeypatch, tok):
    """make(answer) -> FakeLlama behind cli's HTTP session, with the fake tokenizer as the
    server's /tokenize and /apply-template."""
    def make(answer):
        fake = FakeLlama(tok, answer)
        monkeypatch.setattr(cli, "LOCAL_HTTP", fake)
        monkeypatch.setattr(cli, "ServerTokenizer",
                            lambda base_url, **k: fake.tok_urls.append(base_url) or tok)
        return fake
    return make


@pytest.fixture
def no_server(monkeypatch):
    monkeypatch.setattr(cli, "LlamaServer", lambda *a, **k: pytest.fail("a server was started"))


@pytest.fixture
def doc(tmp_path) -> Path:
    path = tmp_path / "doc.txt"
    path.write_text(DOC, encoding="utf-8")
    return path


def ask_args(doc: Path, *extra: str, kind: str = "number") -> list[str]:
    return ["ask", "--doc", str(doc), "--question", QUESTION, "--kind", kind, *extra]


def answer(text: str, *margins: float):
    return lambda prompt: (text, margins or (0.98,))


# ---------------------------------------------------------------- request
def test_kinds_map_to_scenarios():
    assert ask.KIND_SCENARIOS == {"number": Scenario.S2, "hash": Scenario.S3,
                                  "ip": Scenario.S6, "text": Scenario.S1}
    assert tuple(ask.KIND_SCENARIOS) == cli.ASK_KINDS


def test_url_asks_the_running_server_with_the_experiment_request(llama, no_server, doc, tok):
    fake = llama(answer("4817305"))
    assert main(ask_args(doc, "--url", URL + "/")) == 0
    assert fake.tok_urls == [URL]
    [call] = fake.calls
    prompt = f"<user>{DOC.rstrip()}\n\n{QUESTION} {ANSWER_INSTRUCTION}</user>"
    assert call["url"] == URL + "/completion" and call["timeout"] == REQUEST_TIMEOUT_S
    assert call["json"] == {"prompt": prompt, "n_predict": 64, "temperature": 0.0, "top_k": 1,
                            "seed": 20261208, "n_probs": 2, "cache_prompt": False,
                            "stream": False}
    task = Task("k", "m", Scenario.S2, 1, 0, 0, prompt, len(tok.tokenize(prompt)), "")
    assert call["json"] == build_payload(task)       # the experiment's payload, unchanged


def test_url_with_gpus_is_refused(llama, no_server, doc, capsys):
    fake = llama(answer("4817305"))
    assert main(ask_args(doc, "--url", URL, "--gpus", "0")) == 2
    assert "--gpus" in capsys.readouterr().err and fake.calls == []


def test_without_url_model_and_kv_are_needed(llama, no_server, doc, capsys):
    fake = llama(answer("4817305"))
    assert main(ask_args(doc, "--model-id", LLAMA.id)) == 2
    assert "--kv" in capsys.readouterr().err and fake.calls == []


def test_truncated_response_is_not_used(monkeypatch, llama, no_server, doc, capsys, tok):
    fake = llama(answer("4817305"))
    real = fake.post

    def truncated(url, json=None, timeout=None):
        r = real(url, json=json, timeout=timeout)
        r._body["truncated"] = True
        return r

    monkeypatch.setattr(fake, "post", truncated)
    assert main(ask_args(doc, "--url", URL)) == 2
    assert "truncated" in capsys.readouterr().err


def test_too_long_prompt_is_refused_before_asking(monkeypatch, llama, no_server, doc, capsys):
    fake = llama(answer("4817305"))
    monkeypatch.setattr(ask, "MAX_PROMPT_TOKENS", 10)
    assert main(ask_args(doc, "--url", URL)) == 2
    assert "--split" in capsys.readouterr().err and fake.calls == []


# ---------------------------------------------------------------- own server
@pytest.fixture
def servers(monkeypatch, tmp_path):
    """Fake llama-server processes (cli.LlamaServer): the log shows the K/V types of the
    command (or log_kv[0]) and a slot of its -c."""
    started: list = []
    log_kv: list = []

    class FakeServer:
        def __init__(self, cmd, log_path, port, kill_after_s=5.0, env=None):
            self.cmd, self.log_path, self.port, self.env = cmd, Path(log_path), port, env
            k, v = log_kv[0] if log_kv else (cmd[cmd.index("-ctk") + 1],
                                              cmd[cmd.index("-ctv") + 1])
            self.log = KV_LINE.format(k=k, v=v) + SLOT_LINE.format(n=cmd[cmd.index("-c") + 1])
            self.stopped = False
            started.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stop()

        def start(self, timeout_s=600):
            return parse_server_log(self.log)

        def read_log(self):
            return self.log

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(cli, "LlamaServer", FakeServer)
    monkeypatch.setattr(cli, "probe_features", lambda b: NO_FEATS)
    monkeypatch.setattr(cli, "_port_free", lambda port: True)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))     # the server log
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    models = tmp_path / "models"
    models.mkdir()
    (models / LLAMA.gguf_file).write_bytes(b"GGUF")
    opts = ["--binary", str(binary), "--models", str(models), "--port", "8093"]
    return started, log_kv, opts


def test_starts_a_server_as_the_experiment_does_and_stops_it(llama, servers, doc):
    started, _, opts = servers
    fake = llama(answer("4817305"))
    assert main(ask_args(doc, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0", *opts)) == 0
    [srv] = started
    cmd = srv.cmd
    assert cmd[cmd.index("-c") + 1] == str(CTX_SIZE) == "131072"
    assert (cmd[cmd.index("-ctk") + 1], cmd[cmd.index("-ctv") + 1]) == ("q4_0", "q4_0")
    assert Path(cmd[cmd.index("-m") + 1]).name == LLAMA.gguf_file
    assert cmd[cmd.index("--port") + 1] == "8093" and srv.port == 8093
    assert srv.stopped
    assert fake.tok_urls == ["http://127.0.0.1:8093"]
    assert [c["url"] for c in fake.calls] == ["http://127.0.0.1:8093/completion"]


def test_qwen_server_starts_at_its_combo_ctx(monkeypatch, llama, servers, doc, capsys):
    # C6 (Qwen2.5-7B) runs at its own server ctx (Combo.ctx, QWEN_CTX): llama.cpp caps a
    # larger -c to the model's 32,768-token training context, so CTX_SIZE fails the slot check
    started, _, opts = servers
    qwen = COMBOS["C6"]
    (Path(opts[opts.index("--models") + 1]) / qwen.model.gguf_file).write_bytes(b"GGUF")
    fake_server = cli.LlamaServer

    def capped(cmd, *args, **kwargs):
        srv = fake_server(cmd, *args, **kwargs)
        n = cmd[cmd.index("-c") + 1]
        srv.log = srv.log.replace(SLOT_LINE.format(n=n), SLOT_LINE.format(n=min(int(n), QWEN_CTX)))
        return srv

    monkeypatch.setattr(cli, "LlamaServer", capped)
    llama(answer("4817305"))
    assert main(ask_args(doc, "--model-id", qwen.model.id, "--kv", "q4_0-q4_0", *opts)) == 0
    [srv] = started
    assert srv.cmd[srv.cmd.index("-c") + 1] == str(qwen.ctx) == str(QWEN_CTX) == "32768"
    assert "ctx 32768" in capsys.readouterr().err and srv.stopped


def test_server_with_other_kv_types_is_refused(llama, servers, doc, capsys):
    started, log_kv, opts = servers
    log_kv.append(("f16", "f16"))
    fake = llama(answer("4817305"))
    assert main(ask_args(doc, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0", *opts)) == 2
    assert "q4_0-q4_0" in capsys.readouterr().err
    assert fake.calls == [] and started[0].stopped


def test_rotation_off_leaves_check_3_out(monkeypatch, llama, servers, doc, capsys):
    _, _, opts = servers
    llama(answer("4817305"))
    monkeypatch.setenv(ROTATION_OFF_VAR, "1")
    assert main(ask_args(doc, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0", "--json", *opts)) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reliable_length"] is None and out["over_reliable"] is None


# ---------------------------------------------------------------- checks and guidance
def test_answer_carries_the_checks_of_verify(llama, no_server, doc, capsys, tok):
    fake = llama(answer("The code is 4817305.", 0.5, 0.6))
    assert main(ask_args(doc, "--url", URL, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0",
                         "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    prompt = fake.calls[0]["json"]["prompt"]
    resp = fake.post(URL, json={"prompt": prompt})._body
    expected = check(scenario="S2", document=DOC, output="The code is 4817305.",
                     top2=extract_top2(resp), doc_tokens=len(tok.tokenize(prompt)), combo="C1",
                     kv="q4_0-q4_0", reliable=load_reliable_table())
    assert {k: out[k] for k in (*CHECK_KEYS, "evidence", "evidence_total")} == expected
    assert out["evidence_total"] == 1 and out["unextracted"] is False
    assert out["extracted"] == "4817305" and out["absent"] is False
    assert out["confidence"] == pytest.approx(0.55) and out["low_confidence"] is True
    assert out["warn"] is True and out["reliable_length"] is not None
    assert out["over_reliable"] is False
    assert [e["line"] for e in out["evidence"]] == [2]
    assert out["document_tokens"] == len(tok.tokenize(DOC)) and out["own_server"] is False
    assert out["guidance"] == guidance(expected, "q4_0-q4_0",
                                       document_tokens=len(tok.tokenize(DOC)), own_server=False)
    assert (out["mode"], out["kind"], out["scenario"], out["combo"]) == ("single", "number",
                                                                        "S2", "C1")


def test_warned_answer_prints_checks_evidence_and_guidance(llama, no_server, doc, capsys):
    llama(answer("The code is 4817305.", 0.5, 0.6))
    assert main(ask_args(doc, "--url", URL, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0")) == 0
    out = capsys.readouterr().out
    assert "뽑은 값: 4817305" in out
    assert "확신도: 0.550 [###########---------]" in out
    assert "1단계 문자열: 문서에 있음" in out and "2단계 확신도: 확신 낮음 (0.550 ≤ 0.79)" in out
    assert "3단계 길이: 신뢰 길이 안" in out
    assert "판정: 경고" in out
    assert "근거 줄 (값이 든 줄 1개와 앞뒤 한 줄, '>'가 그 줄):" in out
    assert "> 2 | The access code for the old archive room is 4817305." in out
    steps = guidance_lines(out)
    assert [s[:3] for s in steps] == ["(1)", "(2)", "(3)"]
    assert "근거 줄" in steps[0] and "압축을 낮춰" in steps[2]
    # a short document is one piece: --split would send the same request again
    assert "--split" not in steps[1] and "나눌 것이 없습니다" in steps[1]
    assert REGISTERED_FIX in steps[2] and "Llama Q4_K_M 8/33, Gemma 10/31" in steps[2]
    assert "Llama 8/33" not in out          # the Q4_K_M model: Llama Q8_0 is not counted


def guidance_lines(out: str) -> list[str]:
    lines = out.splitlines()
    return [ln.strip() for ln in lines[lines.index("경고 뒤 할 일 (순서대로):") + 1:]]


def test_url_guidance_says_how_to_restart_that_server(llama, no_server, doc, capsys):
    # with --url, --kv only names the running server: pointing at --kv would change nothing
    llama(answer("The code is 4817305.", 0.5))
    assert main(ask_args(doc, "--url", URL, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0")) == 0
    third = guidance_lines(capsys.readouterr().out)[2]
    assert "-ctk f16 -ctv f16" in third and "--url 없이 --kv f16-f16" in third
    assert REGISTERED_FIX in third


def test_own_server_guidance_points_to_kv(llama, servers, doc, capsys):
    _, _, opts = servers
    llama(answer("The code is 4817305.", 0.5))
    assert main(ask_args(doc, "--model-id", LLAMA.id, "--kv", "q4_0-q4_0", *opts)) == 0
    third = guidance_lines(capsys.readouterr().out)[2]
    assert "(--kv f16-f16)" in third and "-ctk" not in third and "--url" not in third
    assert REGISTERED_FIX in third


def test_long_document_guidance_suggests_split(llama, no_server, long_doc, capsys):
    llama(answer("The code is 4817305.", 0.5))
    assert main(ask_args(long_doc, "--url", URL)) == 0
    second = guidance_lines(capsys.readouterr().out)[1]
    assert second.startswith("(2) 문서를 나눠 다시 물어보세요(ask --split)")
    # its effect is not measured: the registered proxy (32K document of the same needle) only
    assert second.endswith(f"({ask.SPLIT_EFFECT})")
    assert "효과는 아직 재지 않음" in second and "오답 81개 중 68개" in second


def test_value_not_in_document_warns(llama, no_server, doc, capsys):
    llama(answer("1234567"))
    assert main(ask_args(doc, "--url", URL)) == 0
    out = capsys.readouterr().out
    # a number is compared as its bare digits
    assert "1단계 문자열: 문서에 없음 (쉼표·공백 없이 비교)" in out and "2단계 확신도: 통과" in out
    assert "판정: 경고" in out and "문서에 그대로 없어" in out
    assert "3단계 길이: 모델·압축을 몰라 표시하지 않음" in out    # --url without --model-id


def test_hash_not_in_document_has_no_digit_note(llama, no_server, doc, capsys):
    llama(answer("ffffffffffffffffffffffffffffffff"))
    assert main(ask_args(doc, "--url", URL, kind="hash")) == 0
    out = capsys.readouterr().out
    assert "1단계 문자열: 문서에 없음" in out and "쉼표·공백 없이" not in out


def test_confident_answer_in_document_has_no_guidance(llama, no_server, doc, capsys):
    llama(answer("4817305"))
    assert main(ask_args(doc, "--url", URL)) == 0
    out = capsys.readouterr().out
    assert "판정: 경고 없음" in out and "경고 뒤 할 일" not in out


def test_text_question_has_no_string_check(llama, no_server, doc, capsys):
    llama(answer("It is about startups.", 0.3))
    assert main(ask_args(doc, "--url", URL, "--json", kind="text")) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scenario"] == "S1" and out["extracted"] is None and out["absent"] is None
    assert out["warn"] is True and out["evidence"] == []
    assert out["guidance"][0].startswith("(1)") and "뽑은 값이 없어" in out["guidance"][0]


def test_refusal_is_reported_apart(llama, no_server, doc, capsys):
    llama(answer("The document does not mention it."))
    assert main(ask_args(doc, "--url", URL)) == 0
    assert "판정: 거절 (모델이 답하지 않음)" in capsys.readouterr().out
    llama(answer(""))                                           # an empty answer too
    assert main(ask_args(doc, "--url", URL)) == 0
    assert "판정: 거절 (모델이 답하지 않음)" in capsys.readouterr().out


def test_unextracted_answer_is_not_a_refusal(llama, no_server, doc, capsys):
    # an answer the number extraction does not read is not a refusal: a person must look
    llama(answer("The code is four million eight hundred.", 0.95))
    assert main(ask_args(doc, "--url", URL)) == 0
    out = capsys.readouterr().out
    assert ("판정: 값을 뽑지 못함 (number는 5~9자리 숫자, hash는 8자리 이상 16진수, ip는 "
            "IPv4만 뽑음) — 답을 직접 확인하세요") in out
    assert "거절" not in out
    assert main(ask_args(doc, "--url", URL, "--json")) == 0
    rep = json.loads(capsys.readouterr().out)
    # verify.check's keys stay as they are (nothing extracted: "refusal"); ask marks it
    assert rep["refusal"] is True and rep["extracted"] is None and rep["unextracted"] is True
    # an unextracted answer with low confidence keeps its warning
    llama(answer("The code is four million eight hundred.", 0.3))
    assert main(ask_args(doc, "--url", URL)) == 0
    assert "답을 직접 확인하세요 · 경고" in capsys.readouterr().out


def test_unextracted_needs_a_literal_kind_and_a_non_refusal():
    assert ask.unextracted(Scenario.S2, "four million", None) is True
    assert ask.unextracted(Scenario.S2, "4817305", "4817305") is False
    assert ask.unextracted(Scenario.S2, "Not found in the text.", None) is False
    assert ask.unextracted(Scenario.S2, "  ", None) is False
    assert ask.unextracted(Scenario.S6, "the server at home", None) is True
    assert ask.unextracted(Scenario.S1, "smoked paprika", None) is False     # text: no value


def test_kind_help_states_the_extraction_limits(capsys):
    assert main(["ask", "--help"]) == 0
    help_text = " ".join(capsys.readouterr().out.split())
    for limit in ("number 5-9 digits", "8 or more hex digits", "IPv4 address only",
                  "값을 뽑지 못함"):
        assert limit in help_text, limit
    assert ask.EXTRACT_LIMITS == "number는 5~9자리 숫자, hash는 8자리 이상 16진수, ip는 IPv4만 뽑음"


def test_evidence_count_when_more_lines_hold_the_value(llama, no_server, tmp_path, capsys):
    path = tmp_path / "many.txt"
    path.write_text("".join(f"line {i} says 4817305.\n" for i in range(7)), encoding="utf-8")
    llama(answer("4817305", 0.5))
    assert main(ask_args(path, "--url", URL)) == 0
    out = capsys.readouterr().out
    assert "근거 줄 (값이 든 줄 총 7개 중 처음 5개와 앞뒤 한 줄, '>'가 그 줄):" in out
    assert main(ask_args(path, "--url", URL, "--json")) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["evidence_total"] == 7 and len(rep["evidence"]) == 5


def test_printed_text_has_no_control_characters_and_long_lines_are_cut(llama, no_server,
                                                                        tmp_path, capsys):
    long_line = ("x" * 1000 + " The code is 4817305. " + "y" * 1000)
    path = tmp_path / "ctl.txt"
    path.write_text("before \x1b[2J\x1b]0;title\x07line\n" + long_line + "\nafter‮ line\n",
                    encoding="utf-8")
    llama(answer("\x1b[31m4817305\x1b[0m\x07 is it\x9b\nreally", 0.5))
    assert main(ask_args(path, "--url", URL)) == 0
    out = capsys.readouterr().out
    assert not any(ch in out for ch in "\x1b\x07\x9b‮")
    assert "답: 4817305 is it really" in out
    assert "  1 | before line" in out and "  3 | after line" in out
    [hit] = [ln for ln in out.splitlines() if ln.startswith("  > 2 | ")]
    text = hit[len("  > 2 | "):]
    assert len(text) <= ask.PRINT_MAX_CHARS and text.startswith("…") and text.endswith("…")
    assert "The code is 4817305." in text                 # cut around the value
    assert ask.cut("a" * 400) == "a" * 299 + "…"
    assert ask.cut("a" * 400, tail=True) == "…" + "a" * 299
    assert ask.cut("short") == "short" and ask.cut("b" * 300) == "b" * 300
    assert ask.printable("a\tb\r\nc d\x00e") == "a b  c de"


def test_url_on_another_host_prints_a_notice(llama, no_server, doc, capsys):
    llama(answer("4817305"))
    assert main(ask_args(doc, "--url", "http://192.0.2.10:8090")) == 0
    err = capsys.readouterr().err
    assert "알림: 문서 전체를 192.0.2.10의 llama-server로 보냅니다 (HTTP, 암호화 없음)" in err
    for local in (URL, "http://localhost:8090", "http://[::1]:8090", "http://127.0.0.2:8090"):
        assert main(ask_args(doc, "--url", local)) == 0
        assert "알림" not in capsys.readouterr().err, local
    assert cli._remote_url_notice("https://gpu.example.org/") == (
        "알림: 문서 전체를 gpu.example.org의 llama-server로 보냅니다 (HTTPS)")


def test_guidance_order_and_wording():
    base = {"warn": True, "absent": False, "extracted": "4817305"}
    long = SPLIT_MAX_TOKENS + 1
    assert guidance({**base, "warn": False}, document_tokens=long) == []
    steps = guidance(base, "q4_0-q4_0", document_tokens=long)
    assert [s[:3] for s in steps] == ["(1)", "(2)", "(3)"]
    assert "근거 줄" in steps[0] and "ask --split" in steps[1] and "압축을 낮춰" in steps[2]
    assert "(--kv f16-f16)" in steps[2]
    assert REGISTERED_FIX == "등록 실험에서 압축을 끄면 오답의 24~32%만 고쳐졌다"
    assert REGISTERED_FIX in steps[2]
    assert guidance(base, document_tokens=long) == steps        # KV not known: same wording
    assert "문서에 그대로 없어" in guidance({**base, "absent": True}, document_tokens=long)[0]
    assert "뽑은 값이 없어" in guidance({**base, "extracted": None}, document_tokens=long)[0]
    f16 = guidance(base, "f16-f16", document_tokens=long)
    assert f16[:2] == steps[:2] and "더 낮출 수 없습니다" in f16[2] and REGISTERED_FIX not in f16[2]
    url = guidance(base, "q4_0-q4_0", document_tokens=long, own_server=False)
    assert url[:2] == steps[:2]
    assert "-ctk f16 -ctv f16" in url[2] and "--url 없이 --kv f16-f16" in url[2]
    assert REGISTERED_FIX in url[2]
    short = guidance(base, "q4_0-q4_0", document_tokens=SPLIT_MAX_TOKENS)
    assert [s[:3] for s in short] == ["(1)", "(2)", "(3)"]          # numbering kept
    assert short[0] == steps[0] and short[2] == steps[2]
    assert "--split" not in short[1] and "30,720토큰" in short[1] and "같은 질문" in short[1]
    # never "ask again with the same setting": greedy decoding answers the same
    assert not any("같은 설정" in s for s in steps + f16 + url + short)


def test_splittable_is_where_split_document_cuts(tok):
    exact = lines_doc([40] * 768)                                  # 30,720 tokens
    assert not splittable(len(tok.tokenize(exact))) and len(split_document(exact, tok)) == 1
    over = exact + "one\n"                                         # 30,721 tokens
    assert splittable(len(tok.tokenize(over))) and len(split_document(over, tok)) == 2


# ---------------------------------------------------------------- split
def lines_doc(sizes: list[int]) -> str:
    """A document whose line i (0-based) has sizes[i] words, all lines ending in newline."""
    return "".join(" ".join(f"w{i}x{j}" for j in range(n)) + "\n" for i, n in enumerate(sizes))


def assert_pieces(document: str, pieces: list[dict], tok, max_tokens: int, overlap: int):
    lines = document.splitlines(keepends=True)
    assert pieces[0]["first_line"] == 1 and pieces[-1]["last_line"] == len(lines)
    for p in pieces:
        # cut at line boundaries: the piece is exactly its lines
        assert p["text"] == "".join(lines[p["first_line"] - 1:p["last_line"]])
        assert p["tokens"] == len(tok.tokenize(p["text"])) <= max_tokens
    for prev, p in zip(pieces, pieces[1:]):
        assert prev["first_line"] < p["first_line"] <= prev["last_line"] < p["last_line"]
        shared = "".join(lines[p["first_line"] - 1:prev["last_line"]])
        assert p["overlap_tokens"] == len(tok.tokenize(shared)) >= overlap
    assert pieces[0]["overlap_tokens"] == 0
    assert [p["index"] for p in pieces] == list(range(1, len(pieces) + 1))


def test_split_cap_overlap_and_line_boundaries(tok):
    document = lines_doc([(i * 7) % 11 + 1 for i in range(200)])
    pieces = split_document(document, tok, max_tokens=50, overlap=10)
    assert len(pieces) > 5
    assert_pieces(document, pieces, tok, 50, 10)


def test_split_defaults_30720_tokens_and_512_overlap(tok):
    assert (SPLIT_MAX_TOKENS, SPLIT_OVERLAP_TOKENS) == (30_720, 512)
    document = lines_doc([40] * 2000)                     # 80,000 tokens
    pieces = split_document(document, tok)
    assert len(pieces) == 3
    assert_pieces(document, pieces, tok, SPLIT_MAX_TOKENS, SPLIT_OVERLAP_TOKENS)


class JoinedNewlineTokenizer:
    """One token per word, plus one per newline that has text after it: a line alone
    undercounts what it costs inside a piece."""

    def tokenize(self, text: str) -> list[int]:
        return [0] * (len(text.split()) + text.rstrip("\n").count("\n"))


def test_split_measures_each_piece_whole():
    tok = JoinedNewlineTokenizer()
    document = lines_doc([4] * 60)
    pieces = split_document(document, tok, max_tokens=40, overlap=6)
    assert_pieces(document, pieces, tok, 40, 6)
    # the lines' own counts (4 each) would put 10 lines (49 tokens whole) in a piece
    assert max(p["tokens"] for p in pieces) == 39 and pieces[0]["last_line"] == 8


def test_split_short_document_is_one_piece(tok):
    [piece] = split_document(DOC, tok)
    assert (piece["first_line"], piece["last_line"], piece["overlap_tokens"]) == (1, 4, 0)
    assert piece["text"] == DOC


def test_split_refuses_a_line_longer_than_a_piece(tok):
    with pytest.raises(AskError, match="줄 3이 60토큰이라"):
        split_document(lines_doc([5, 5, 60, 5]), tok, max_tokens=50, overlap=4)
    with pytest.raises(AskError, match="줄 1이 60토큰이라"):
        split_document(lines_doc([60, 5]), tok, max_tokens=50, overlap=4)
    with pytest.raises(AskError, match="비어"):
        split_document("", tok)


def test_split_refuses_when_the_overlap_leaves_no_room(tok):
    # the overlap after the first piece is its line 2 (30 words): with line 3 (25), 55 > 50
    with pytest.raises(AskError, match="줄 3\\(25토큰\\)이 20토큰 겹침과 함께"):
        split_document(lines_doc([10, 30, 25]), tok, max_tokens=50, overlap=20)


def piece(i: int, output: str, conf: float | None, refusal: bool = False,
          extracted: str | None = None, warn: bool = False, unextracted: bool = False) -> dict:
    return {"index": i, "output": output, "confidence": conf, "refusal": refusal,
            "extracted": extracted, "warn": warn, "unextracted": unextracted}


def test_verdict_agree_ignores_refusals_and_normalizes():
    v = split_verdict([piece(1, "not found", 0.9, refusal=True),
                       piece(2, "4,817,305", 0.8, extracted="4817305"),
                       piece(3, "It is 4817305.", 0.95, extracted="4817305")])
    # the three-way rule is kept; the text says how many pieces answered
    assert (v["verdict"], v["verdict_text"]) == (AGREE, "일치 (조각 3개 중 2개가 답함)")
    assert (v["n_answering"], v["any_warn"]) == (2, False)
    assert v["answers"] == [{"answer": "4817305", "confidence": 0.95, "pieces": [2, 3]}]
    text = split_verdict([piece(1, "The gentle kettle.", 0.9), piece(2, "the gentle kettle", 0.7)])
    assert text["verdict"] == AGREE                       # sentences: scoring.normalize


def test_verdict_agree_says_one_answer_and_warnings():
    # one piece answered and the others refused: still "agree", but the text says so; an
    # agreeing answer with a warning is named
    v = split_verdict([piece(1, "", 0.9, refusal=True),
                       piece(2, "4817305", 0.5, extracted="4817305", warn=True),
                       piece(3, "unknown", 0.9, refusal=True, warn=True)])
    assert v["verdict"] == AGREE
    assert v["verdict_text"] == "일치 (조각 3개 중 1개가 답함, 경고가 붙은 답 포함)"
    assert (v["n_answering"], v["any_warn"]) == (1, True)
    # a refusal's warning is not an answer's
    quiet = split_verdict([piece(1, "4817305", 0.9, extracted="4817305"),
                           piece(2, "unknown", 0.3, refusal=True, warn=True)])
    assert quiet["any_warn"] is False and "경고" not in quiet["verdict_text"]


def test_verdict_counts_unextracted_answers_as_answers():
    # nothing extracted but not a refusal: compared by the normalized output
    v = split_verdict([piece(1, "Four million.", 0.9, refusal=True, unextracted=True),
                       piece(2, "four million", 0.8, refusal=True, unextracted=True),
                       piece(3, "", 0.9, refusal=True)])
    assert (v["verdict"], v["n_answering"]) == (AGREE, 2)
    assert v["answers"] == [{"answer": "four million", "confidence": 0.9, "pieces": [1, 2]}]
    mixed = split_verdict([piece(1, "four million", 0.9, refusal=True, unextracted=True),
                           piece(2, "4817305", 0.8, extracted="4817305")])
    assert mixed["verdict"] == DIFFER and mixed["n_answering"] == 2


def test_verdict_one_piece_is_not_agreement():
    for p in (piece(1, "4817305", 0.9, extracted="4817305"), piece(1, "", 0.9, refusal=True)):
        v = split_verdict([p])
        assert v["verdict"] == ONE_PIECE and "일치" not in v["verdict_text"]
        assert v["verdict_text"].startswith("조각이 1개라 전체 질문과 같음")


def test_split_on_a_one_piece_document_does_not_report_agreement(llama, no_server, doc, capsys):
    fake = llama(answer("The code is 4817305.", 0.5))
    assert main(ask_args(doc, "--url", URL, "--split")) == 0
    out = capsys.readouterr().out
    assert len(fake.calls) == 1 and "나눠 묻기: 조각 1개" in out
    assert "묶음 판정: 조각이 1개라 전체 질문과 같음" in out and "일치" not in out
    assert main(ask_args(doc, "--url", URL, "--split", "--json")) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == ONE_PIECE


def test_verdict_no_answer_when_every_piece_refuses():
    v = split_verdict([piece(1, "", 0.9, refusal=True), piece(2, "unknown", None, refusal=True)])
    assert (v["verdict"], v["verdict_text"], v["answers"]) == (
        NO_ANSWER, "답 없음 (조각 2개 중 0개가 답함)", [])
    assert (v["n_answering"], v["any_warn"]) == (0, False)


def test_verdict_differ_lists_answers_by_confidence():
    v = split_verdict([piece(1, "1111111", 0.5, extracted="1111111"),
                       piece(2, "4817305", 0.95, extracted="4817305"),
                       piece(3, "1111111", 0.7, extracted="1111111"),
                       piece(4, "2222222", None, extracted="2222222"),
                       piece(5, "", 0.99, refusal=True)])
    assert (v["verdict"], v["verdict_text"]) == (
        DIFFER, "갈림 — 사람 확인 필요 (조각 5개 중 4개가 답함)")
    assert v["n_answering"] == 4
    assert v["answers"] == [{"answer": "4817305", "confidence": 0.95, "pieces": [2]},
                            {"answer": "1111111", "confidence": 0.7, "pieces": [1, 3]},
                            {"answer": "2222222", "confidence": None, "pieces": [4]}]


NEEDLE_LINE = 1500      # 1-based line of the needle in the split document (second piece)


@pytest.fixture
def long_doc(tmp_path) -> Path:
    lines = [" ".join(f"w{i}x{j}" for j in range(30)) for i in range(2500)]   # 75,000 tokens
    lines[NEEDLE_LINE - 1] = "The access code for the old archive room is 4817305."
    path = tmp_path / "long.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_split_asks_every_piece_and_agrees(llama, no_server, long_doc, capsys, tok):
    fake = llama(lambda p: ("4817305", (0.97,)) if "4817305" in p else ("I cannot find it.",
                                                                        (0.9,)))
    assert main(ask_args(long_doc, "--url", URL, "--split", "--json")) == 0
    out = json.loads(capsys.readouterr().out)
    pieces = out["pieces"]
    assert len(fake.calls) == len(pieces) == 3
    for p, call in zip(pieces, fake.calls):
        assert p["tokens"] <= SPLIT_MAX_TOKENS and "text" not in p
        assert call["json"]["n_probs"] == 2 and call["json"]["prompt"].startswith("<user>")
    assert [p["refusal"] for p in pieces] == [True, False, True]
    assert pieces[1]["first_line"] <= NEEDLE_LINE <= pieces[1]["last_line"]
    assert [e["line"] for e in pieces[1]["evidence"]] == [NEEDLE_LINE]   # lines of the whole doc
    assert (out["verdict"], out["verdict_text"]) == (AGREE, "일치 (조각 3개 중 1개가 답함)")
    assert (out["n_answering"], out["any_warn"]) == (1, False)
    assert out["note"] == SPLIT_NOTE == "답이 없는 조각에서 모델이 지어낸 답을 낼 수 있다(아직 측정 안 함)"


def test_split_progress_and_evidence_line_numbers(llama, no_server, long_doc, capsys):
    llama(lambda p: ("4817305", (0.97,)) if "4817305" in p else ("I cannot find it.", (0.9,)))
    assert main(ask_args(long_doc, "--url", URL, "--split")) == 0
    captured = capsys.readouterr()
    err = captured.err.splitlines()
    # one line before the line counting (the tokenizer reads the whole document first)
    assert err[0] == "문서를 나누는 중…" and err[1].startswith("묻는 중: 조각 1/3")
    [second] = [ln for ln in captured.out.splitlines() if ln.startswith("  조각 2 ")]
    assert second.endswith(f" · 근거 줄 {NEEDLE_LINE:,} (값이 든 줄 1개)")
    assert "묶음 판정: 일치 (조각 3개 중 1개가 답함)" in captured.out


def test_split_prints_unextracted_pieces_as_answers(llama, no_server, long_doc, capsys):
    llama(lambda p: ("It is four million.", (0.9,)))
    assert main(ask_args(long_doc, "--url", URL, "--split")) == 0
    out = capsys.readouterr().out
    assert out.count('답 "It is four million." → 값을 뽑지 못함') == 3 and "거절" not in out
    assert f"값을 뽑지 못한 답: {ask.EXTRACT_LIMITS} — 답을 직접 확인하세요" in out
    assert "묶음 판정: 일치 (조각 3개 중 3개가 답함)" in out


def test_split_differing_answers_print_for_a_person(llama, no_server, long_doc, capsys):
    llama(lambda p: ("4817305", (0.97,)) if "4817305" in p else ("It is 7654321.", (0.4, 0.5)))
    assert main(ask_args(long_doc, "--url", URL, "--split")) == 0
    out = capsys.readouterr().out
    assert "나눠 묻기: 조각 3개" in out
    verdict = "묶음 판정: 갈림 — 사람 확인 필요 (조각 3개 중 3개가 답함)"
    assert verdict in out
    lines = out.splitlines()
    at = lines.index(verdict)
    assert lines[at + 1].strip().startswith("4817305 (확신도 0.970, 조각 2)")
    assert lines[at + 2].strip().startswith("7654321 (확신도 0.450, 조각 1, 3)")
    assert f"주의: {SPLIT_NOTE}" in out
    assert "경고: 문서에 없음, 확신 낮음" in out
