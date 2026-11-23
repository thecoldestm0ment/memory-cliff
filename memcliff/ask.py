"""`ask`: one question about one document, asked as the experiment asked it, with the three
checks of memcliff.verify, evidence lines and what to do after a warning (docs/plan.md Task 30,
docs/verifier_plan.md); --split asks again piece by piece.

Request: the experiment's prompt (tasks.make_prompt: the chat template around the document,
a blank line, the question and ANSWER_INSTRUCTION; trailing line breaks of the document are
dropped) and payload (runner.build_payload: greedy, n_predict 64 (S8 160), n_probs 2, prompt cache
off), the response checked as runner.validate_response checks a trial (not truncated, prompt
tokens within +-2). A prompt longer than the experiment's longest (MAX_PROMPT_TOKENS, 129,024)
is refused: --split asks on pieces. --kind picks the scenario whose extraction grades the
answer (KIND_SCENARIOS): number S2, hash S3, ip S6, text S1 (EXTRACT_LIMITS: what each
extracts).

Checks: verify.check on the answer (warn = check 1 or 2; check 3, run1's reliable length of
the same model, KV condition and scenario, is shown only; a refusal is reported apart).
verify.check calls an answer with nothing extracted a refusal, as scoring grades it; ask says
"값을 뽑지 못함" instead ("unextracted") when the kind is not text and the output is not empty
and not a refusal by scoring's refusal test (scoring.is_refusal): the model answered something
the extraction does not read, and a person must look at it.
guidance(): after a warning, the fixed order of docs/plan.md (확인 도우미 공통 제약): (1) look
at the evidence lines, (2) ask again on pieces of the document, with its effect not measured
yet and the registered proxy (SPLIT_EFFECT: of the non-refusal wrong answers at 64K tokens or
more in run1, 68 of 81 were right for the same needle, position and repeat in the 32K
document: Llama Q4_K_M 36/36, Llama Q8_0 6/6, Gemma 26/39), (3) if memory allows, ask again
with less KV compression, with the registered effect: turning compression off fixed only
24-32 % of the wrong answers (non-refusal compressed-KV wrong answers fixed by f16 on the same
task: Llama Q4_K_M 8/33, Gemma 10/31). Asking again with the same setting is never suggested:
greedy decoding gives the same answer. So (2) is "nothing to split" for a document of at most
SPLIT_MAX_TOKENS tokens (its one piece is the whole question again), and (3) is "already
uncompressed" for f16-f16; for a server ask did not start (--url, where --kv only names the
running server) (3) says to restart that server with f16 K/V or to run ask without --url.

Split (split_document): the document cut at line boundaries into pieces of at most
SPLIT_MAX_TOKENS tokens (30,720: with the question the prompt stays within 32K), each
overlapping the previous piece by at least SPLIT_OVERLAP_TOKENS (512), counted by the
tokenizer (the server's /tokenize); the same question on every piece, each answer checked
against its piece (evidence line numbers are those of the whole document). A document of at
most SPLIT_MAX_TOKENS tokens is one piece, the whole question: split_verdict says so
("one_piece") and never "agree". Else split_verdict: "agree" when at least one piece answers
(not a refusal; an unextracted answer is an answer, compared by its normalized output) and all
answers are the same after normalization (answer_key), "no_answer" when every piece refuses,
else "differ" (a person must check; answers by confidence, highest first). The verdict text
says how many pieces answered and, for "agree", whether an answer carries a warning. A piece
without the answer may get a made-up answer: not measured yet (SPLIT_NOTE).

Printing: model output and document lines are printed without ANSI escape sequences, control
characters and bidirectional controls (printable), each cut to PRINT_MAX_CHARS characters
("…"; an evidence line around its value).
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Callable, Mapping, Sequence

import requests

from memcliff.config import COMBOS, CTX_HEADROOM, CTX_SIZE, Scenario
from memcliff.runner import (
    REQUEST_TIMEOUT_S, InvalidResponse, build_payload, extract_top2, validate_response,
)
from memcliff.scoring import is_refusal, normalize
from memcliff.tasks import Task, make_prompt
from memcliff.tokenizer import Tokenizer
from memcliff.verify import CONF_THRESHOLD, LITERAL_SCENARIOS, check

KIND_SCENARIOS: dict[str, Scenario] = {"number": Scenario.S2, "hash": Scenario.S3,
                                       "ip": Scenario.S6, "text": Scenario.S1}
# what scoring.extract_value reads for each kind (number: digit groups joined first)
EXTRACT_LIMITS = "number는 5~9자리 숫자, hash는 8자리 이상 16진수, ip는 IPv4만 뽑음"
UNEXTRACTED_TEXT = f"값을 뽑지 못함 ({EXTRACT_LIMITS}) — 답을 직접 확인하세요"
NUMBER_SCENARIOS = (Scenario.S2.value, Scenario.S7.value)    # values compared as bare digits
NUMBER_COMPARE_NOTE = "(쉼표·공백 없이 비교)"
MAX_PROMPT_TOKENS = CTX_SIZE - CTX_HEADROOM   # 129,024: the experiment's longest prompt
SPLIT_MAX_TOKENS = 30_720
SPLIT_OVERLAP_TOKENS = 512
BAR_WIDTH = 20
PRINT_MAX_CHARS = 300
NO_COMPRESSION = "f16-f16"
REGISTERED_FIX = "등록 실험에서 압축을 끄면 오답의 24~32%만 고쳐졌다"
REGISTERED_FIX_COUNTS = "Llama Q4_K_M 8/33, Gemma 10/31"
SPLIT_EFFECT = ("효과는 아직 재지 않음 — 등록 실험에서는 64K 이상 문서의 거절이 아닌 오답 81개 중 "
                "68개가 같은 바늘을 32K 문서로 물었을 때 맞았습니다")
SPLIT_NOTE = "답이 없는 조각에서 모델이 지어낸 답을 낼 수 있다(아직 측정 안 함)"
AGREE, NO_ANSWER, DIFFER, ONE_PIECE = "agree", "no_answer", "differ", "one_piece"
VERDICT_TEXT = {AGREE: "일치", NO_ANSWER: "답 없음", DIFFER: "갈림 — 사람 확인 필요",
                ONE_PIECE: "조각이 1개라 전체 질문과 같음 — 나눠서 확인한 것이 아님"}

Post = Callable[..., object]          # requests-style post(url, json=, timeout=)
Progress = Callable[[str], None]


class AskError(RuntimeError):
    """The question could not be asked or its answer cannot be used (message for the user)."""


def scenario_of(kind: str) -> Scenario:
    return KIND_SCENARIOS[kind]


def combo_of(model_id: str | None) -> str | None:
    """The combo id (config.COMBOS) of a model id: the key of the reliable-length table."""
    return next((c.id for c in COMBOS.values() if c.model.id == model_id), None)


# ---------------------------------------------------------------- guidance
def splittable(document_tokens: int) -> bool:
    """Does split_document cut a document of this many tokens into more than one piece?"""
    return document_tokens > SPLIT_MAX_TOKENS


def guidance(result: Mapping, kv: str | None = None, *, document_tokens: int,
             own_server: bool = True) -> list[str]:
    """What to do after a warning, in the fixed order (1)-(3), one sentence each; [] without a
    warning. None of them repeats the same request. `result`: verify.check's keys (absent,
    extracted, warn). `kv`: the K-V condition asked with; for f16-f16 (no compression) step (3)
    says there is nothing to lower. `document_tokens`: the document's tokens (its text alone);
    when it is one piece (splittable() false), step (2) says there is nothing to split.
    `own_server`: ask started llama-server with --kv; False (--url): step (3) says to restart
    that server with f16 K/V or to run ask without --url."""
    if not result.get("warn"):
        return []
    if result.get("absent"):
        first = ("(1) 근거 줄을 보세요: 이 답의 값은 문서에 그대로 없어 근거 줄이 없습니다. "
                 "문서에서 직접 찾아 확인하세요.")
    elif result.get("extracted"):
        first = "(1) 근거 줄을 보세요: 값이 들어 있는 줄이 질문에 맞는 줄인지 확인하세요."
    else:
        first = ("(1) 근거 줄을 보세요: 뽑은 값이 없어 근거 줄을 보여 주지 못합니다. "
                 "답의 낱말로 문서를 직접 찾아 확인하세요.")
    if splittable(document_tokens):
        second = ("(2) 문서를 나눠 다시 물어보세요(ask --split): 조각마다 받은 답이 서로 같은지 "
                  f"봅니다. ({SPLIT_EFFECT})")
    else:
        second = (f"(2) 나눌 것이 없습니다: 문서가 {document_tokens:,}토큰이라 한 조각"
                  f"({SPLIT_MAX_TOKENS:,}토큰 이하)에 다 들어가, 나눠 물어도 같은 질문이 됩니다.")
    effect = f"효과는 작습니다: {REGISTERED_FIX}({REGISTERED_FIX_COUNTS})."
    if kv == NO_COMPRESSION:
        third = f"(3) 이미 압축하지 않은 설정({NO_COMPRESSION})이라 압축을 더 낮출 수 없습니다."
    elif own_server:
        third = f"(3) 메모리가 되면 압축을 낮춰 다시 물어보세요(--kv {NO_COMPRESSION}). {effect}"
    else:
        third = ("(3) 메모리가 되면 압축을 낮춰 다시 물어보세요: 지금 llama-server를 f16 K/V"
                 "(-ctk f16 -ctv f16)로 다시 띄우거나, --url 없이 "
                 f"--kv {NO_COMPRESSION}으로 ask를 실행하세요(--url에서 --kv는 서버를 바꾸지 "
                 f"않습니다). {effect}")
    return [first, second, third]


# ---------------------------------------------------------------- one request
def _task(prompt: str, prompt_tokens: int, scenario: Scenario, label: str) -> Task:
    """The prompt as a runner Task, for build_payload and validate_response (no grid cell, no
    known answer)."""
    return Task(key=label, model_id="", scenario=scenario, length=prompt_tokens, depth_idx=0,
                rep=0, prompt=prompt, prompt_tokens=prompt_tokens, answer="")


def complete(task: Task, *, post: Post, base_url: str,
             timeout_s: float = REQUEST_TIMEOUT_S) -> dict:
    """POST the experiment's payload of `task` to <base_url>/completion; the response as
    runner.run_condition accepts a trial (2xx, a JSON object, validate_response), else
    AskError."""
    url = base_url.rstrip("/") + "/completion"
    try:
        r = post(url, json=build_payload(task), timeout=timeout_s)
        r.raise_for_status()
        resp = r.json()
    except (requests.RequestException, ValueError) as e:
        raise AskError(f"llama-server 요청 실패 ({task.key}, {url}): {e}") from None
    if not isinstance(resp, dict):
        raise AskError(f"llama-server 응답이 JSON 객체가 아님 ({task.key}): "
                       f"{type(resp).__name__}")
    try:
        validate_response(resp, task)
    except InvalidResponse as e:
        raise AskError(f"쓸 수 없는 응답 ({task.key}): {e}") from None
    return resp


def unextracted(scenario: Scenario, output: str, extracted: str | None) -> bool:
    """An answer verify.check calls a refusal only because nothing was extracted: a literal
    kind (not text), nothing extracted, and the output not empty and not a refusal by
    scoring's refusal test."""
    return (scenario.value in LITERAL_SCENARIOS and extracted is None
            and not is_refusal(normalize(output)))


def answered(result: Mapping) -> bool:
    """Did the model answer (not a refusal; an unextracted answer is an answer)?"""
    return not result["refusal"] or bool(result.get("unextracted"))


def ask_text(document: str, question: str, scenario: Scenario, *, tok: Tokenizer, post: Post,
             base_url: str, combo: str | None, kv: str | None, reliable: Mapping | None,
             label: str = "문서") -> dict:
    """Ask `question` about `document` once; {"prompt_tokens", "output"}, verify.check's keys
    (doc_tokens = the prompt's tokens, as a trial's length) and "unextracted"."""
    prompt = make_prompt(document.rstrip("\r\n"), question, tok)
    n = len(tok.tokenize(prompt))
    if n > MAX_PROMPT_TOKENS:
        raise AskError(f"프롬프트가 너무 깁니다({label}): {n:,}토큰 > {MAX_PROMPT_TOKENS:,}토큰"
                       "(실험의 가장 긴 문서). --split으로 나눠 물어보세요")
    resp = complete(_task(prompt, n, scenario, label), post=post, base_url=base_url)
    output = resp.get("content")
    output = output if isinstance(output, str) else ""
    result = check(scenario=scenario.value, document=document, output=output,
                   top2=extract_top2(resp), doc_tokens=n, combo=combo, kv=kv, reliable=reliable)
    return {"prompt_tokens": n, "output": output, **result,
            "unextracted": unextracted(scenario, output, result["extracted"])}


def _header(question: str, kind: str, model_id: str | None, kv: str | None,
            own_server: bool) -> dict:
    return {"question": question, "kind": kind, "scenario": scenario_of(kind).value,
            "model_id": model_id, "combo": combo_of(model_id), "kv": kv,
            "own_server": own_server, "conf_threshold": CONF_THRESHOLD}


def ask(document: str, question: str, kind: str, *, tok: Tokenizer, post: Post, base_url: str,
        model_id: str | None, kv: str | None, reliable: Mapping | None,
        own_server: bool = True, progress: Progress | None = None) -> dict:
    """The report of one question about the whole document: the header (question, kind,
    scenario, model_id, combo, kv, own_server: ask started the server, conf_threshold),
    "document_tokens" (the document's text tokenized whole, as split_document counts it),
    ask_text's keys and "guidance"."""
    head = _header(question, kind, model_id, kv, own_server)
    if progress:
        progress("묻는 중: 문서 전체")
    n_doc = len(tok.tokenize(document))
    result = ask_text(document, question, scenario_of(kind), tok=tok, post=post,
                      base_url=base_url, combo=head["combo"], kv=kv, reliable=reliable)
    return {"mode": "single", **head, "document_tokens": n_doc, **result,
            "guidance": guidance(result, kv, document_tokens=n_doc, own_server=own_server)}


# ---------------------------------------------------------------- split
def split_document(document: str, tok: Tokenizer, max_tokens: int = SPLIT_MAX_TOKENS,
                   overlap: int = SPLIT_OVERLAP_TOKENS) -> list[dict]:
    """Pieces of the document cut at line boundaries (str.splitlines, as verify.evidence_lines
    numbers lines): each of at most `max_tokens` tokens (the piece's text tokenized whole) and,
    after the first, starting where its last lines overlap the previous piece by at least
    `overlap` tokens; together they cover every line. Each piece: {"index" (1-based),
    "first_line", "last_line" (1-based, inclusive), "tokens", "overlap_tokens" (0 for the
    first), "text"}. A document of at most `max_tokens` tokens (tokenized whole) is one piece,
    the whole document, and only then (splittable). AskError for an empty document or a line
    too long to cut this way."""
    lines = document.splitlines(keepends=True)
    if not lines:
        raise AskError("문서가 비어 있습니다")
    whole = len(tok.tokenize(document))
    if whole <= max_tokens:
        return [{"index": 1, "first_line": 1, "last_line": len(lines), "tokens": whole,
                 "overlap_tokens": 0, "text": document}]
    sizes = [len(tok.tokenize(line)) for line in lines]

    def count(a: int, b: int) -> int:
        return len(tok.tokenize("".join(lines[a:b])))

    def stuck(i: int) -> AskError:
        """Line i (0-based) cannot start a piece's new part."""
        why = (f"줄 {i + 1}이 {sizes[i]:,}토큰이라" if sizes[i] > max_tokens
               else f"줄 {i + 1}({sizes[i]:,}토큰)이 {overlap:,}토큰 겹침과 함께")
        return AskError(f"줄 경계로 나눌 수 없습니다: {why} 한 조각({max_tokens:,}토큰)에 "
                        "들어가지 않습니다")

    pieces: list[dict] = []
    start, prev_end, shared = 0, 0, 0
    while True:
        end, total = start, 0
        while end < len(lines) and total + sizes[end] <= max_tokens:
            total += sizes[end]
            end += 1
        n = count(start, end) if end > start else 0
        while end > start and n > max_tokens:     # the lines' own counts can undercount
            end -= 1
            n = count(start, end)
        if end <= prev_end:   # no new line fits (the first piece: prev_end 0, so no line)
            raise stuck(prev_end)
        pieces.append({"index": len(pieces) + 1, "first_line": start + 1, "last_line": end,
                       "tokens": n, "overlap_tokens": shared,
                       "text": "".join(lines[start:end])})
        if end == len(lines):
            return pieces
        nxt = end - 1
        shared = count(nxt, end)
        while nxt > start and shared < overlap:
            nxt -= 1
            shared = count(nxt, end)
        if nxt == start:      # the overlap would be the whole piece: the next one cannot move on
            raise stuck(end)
        start, prev_end = nxt, end


def shift_evidence(evidence: Sequence[Mapping], offset: int) -> list[dict]:
    """Evidence lines of a piece renumbered as lines of the whole document."""
    return [{"line": e["line"] + offset, "text": e["text"],
             "context": [{"line": c["line"] + offset, "text": c["text"]} for c in e["context"]]}
            for e in evidence]


def answer_key(result: Mapping) -> str:
    """The answer compared across pieces: the extracted value (scoring's normalization), or
    for a sentence or unextracted answer (no value) scoring.normalize of the output."""
    value = result.get("extracted")
    return value if value is not None else normalize(result.get("output") or "")


def split_verdict(pieces: Sequence[Mapping]) -> dict:
    """{"verdict": AGREE | NO_ANSWER | DIFFER | ONE_PIECE, "verdict_text", "answers",
    "n_answering", "any_warn"}: answers are the distinct answer_key of the pieces that answered
    (answered()), each {"answer", "confidence" (the highest of its pieces; None without
    probabilities), "pieces"}, highest confidence first; n_answering counts those pieces and
    any_warn says whether one of them carries a warning. One piece is the whole question asked
    once: ONE_PIECE, never AGREE. Else the text adds "조각 N개 중 k개가 답함" and, for AGREE
    with a warned answer, "경고가 붙은 답 포함"."""
    groups: dict[str, dict] = {}
    answering = [p for p in pieces if answered(p)]
    for p in answering:
        g = groups.setdefault(answer_key(p), {"answer": answer_key(p), "confidence": None,
                                              "pieces": []})
        g["pieces"].append(p["index"])
        conf = p.get("confidence")
        if conf is not None and (g["confidence"] is None or conf > g["confidence"]):
            g["confidence"] = conf
    answers = sorted(groups.values(),
                     key=lambda g: (g["confidence"] is None, -(g["confidence"] or 0.0)))
    any_warn = any(bool(p.get("warn")) for p in answering)
    if len(pieces) == 1:
        verdict = ONE_PIECE
        text = VERDICT_TEXT[verdict]
    else:
        verdict = NO_ANSWER if not answers else AGREE if len(answers) == 1 else DIFFER
        extra = [f"조각 {len(pieces)}개 중 {len(answering)}개가 답함"]
        if verdict == AGREE and any_warn:
            extra.append("경고가 붙은 답 포함")
        text = f"{VERDICT_TEXT[verdict]} ({', '.join(extra)})"
    return {"verdict": verdict, "verdict_text": text, "answers": answers,
            "n_answering": len(answering), "any_warn": any_warn}


def ask_split(document: str, question: str, kind: str, *, tok: Tokenizer, post: Post,
              base_url: str, model_id: str | None, kv: str | None, reliable: Mapping | None,
              own_server: bool = True, progress: Progress | None = None) -> dict:
    """The report of the question asked on every piece (split_document): the header,
    "max_piece_tokens", "min_overlap_tokens", "pieces" (the piece without its text, ask_text's
    keys, evidence renumbered for the whole document), split_verdict's keys and "note"."""
    head = _header(question, kind, model_id, kv, own_server)
    if progress:
        progress("문서를 나누는 중…")
    pieces = split_document(document, tok)
    out = []
    for p in pieces:
        if progress:
            progress(f"묻는 중: 조각 {p['index']}/{len(pieces)} (줄 {p['first_line']:,}–"
                     f"{p['last_line']:,}, {p['tokens']:,}토큰)")
        r = ask_text(p["text"], question, scenario_of(kind), tok=tok, post=post,
                     base_url=base_url, combo=head["combo"], kv=kv, reliable=reliable,
                     label=f"조각 {p['index']}")
        r["evidence"] = shift_evidence(r["evidence"], p["first_line"] - 1)
        out.append({**{k: v for k, v in p.items() if k != "text"}, **r})
    return {"mode": "split", **head, "max_piece_tokens": SPLIT_MAX_TOKENS,
            "min_overlap_tokens": SPLIT_OVERLAP_TOKENS, "pieces": out, **split_verdict(out),
            "note": SPLIT_NOTE}


# ---------------------------------------------------------------- what ask prints
def confidence_bar(conf: float | None, width: int = BAR_WIDTH) -> str:
    """"[#####---...]": conf (0-1) of `width` cells filled; "" without a confidence."""
    if conf is None:
        return ""
    filled = round(max(0.0, min(1.0, conf)) * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _conf_text(conf: float | None) -> str:
    if conf is None:
        return "확률 없음"
    return f"{conf:.3f} {confidence_bar(conf)}"


_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[@-Z\\-_])")
_BIDI = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮"
                                "⁦⁧⁨⁩"))


def printable(text: str) -> str:
    """text safe to print on a terminal: ANSI escape sequences, control characters and
    bidirectional controls removed; tabs, line breaks and line/paragraph separators become
    spaces."""
    out = []
    for ch in _ANSI.sub("", text).translate(_BIDI):
        cat = unicodedata.category(ch)
        if ch in "\t\n\r\v\f" or cat in ("Zl", "Zp"):
            out.append(" ")
        elif cat != "Cc":
            out.append(ch)
    return "".join(out)


def cut(text: str, limit: int = PRINT_MAX_CHARS, *, around: str | None = None,
        tail: bool = False) -> str:
    """text in at most `limit` characters, "…" where cut: its start; its end (tail); or a
    window around the first occurrence of `around` (case-insensitive; its start if absent)."""
    if len(text) <= limit:
        return text
    at = text.lower().find(around.lower()) if around else -1
    if at < 0:
        return "…" + text[len(text) - limit + 1:] if tail else text[:limit - 1] + "…"
    span = limit - 2
    a = max(0, min(len(text) - span, at + len(around) // 2 - span // 2))
    b = a + span
    return ("…" if a > 0 else "") + text[a:b] + ("…" if b < len(text) else "")


def _shown(text: str, **kw) -> str:
    """Model output or document text as printed: printable, then cut."""
    return cut(printable(text), **kw)


def stage_texts(report: Mapping) -> list[str]:
    """The three checks of an answer (ask_text's keys plus scenario, combo, kv), one line each."""
    sc, absent = report["scenario"], report["absent"]
    if sc not in LITERAL_SCENARIOS:
        one = "해당 없음 (문장 질문은 값을 뽑지 않음)"
    elif absent is None:
        one = "뽑은 값 없음"
    elif absent:
        one = "문서에 없음" + (f" {NUMBER_COMPARE_NOTE}" if sc in NUMBER_SCENARIOS else "")
    else:
        one = "문서에 있음"
    conf = report["confidence"]
    if conf is None:
        two = "확률을 받지 못해 판정 못 함"
    elif report["low_confidence"]:
        two = f"확신 낮음 ({conf:.3f} ≤ {CONF_THRESHOLD})"
    else:
        two = f"통과 ({conf:.3f} > {CONF_THRESHOLD})"
    n, length, over = report["prompt_tokens"], report["reliable_length"], report["over_reliable"]
    if report.get("combo") is None or report.get("kv") is None:
        three = "모델·압축을 몰라 표시하지 않음 (--model-id, --kv)"
    elif over is None:
        three = "run1에서 재지 않은 조건이라 표시하지 않음"
    elif length is None:
        three = "run1에서 이 조건은 성공률 90%에 든 길이가 없음"
    elif over:
        three = f"측정된 신뢰 길이 초과 ({n:,} > {length:,}토큰)"
    else:
        three = f"신뢰 길이 안 ({n:,} ≤ {length:,}토큰)"
    return [f"1단계 문자열: {one}", f"2단계 확신도: {two}",
            f"3단계 길이: {three} — 표시만, 경고에 넣지 않음"]


def _state(result: Mapping) -> str:
    warned = " · 경고" if result["warn"] else ""
    if result.get("unextracted"):
        return UNEXTRACTED_TEXT + warned
    if result["refusal"]:
        return "거절 (모델이 답하지 않음)" + warned
    return "경고 — 틀렸을 수 있는 답" if result["warn"] else "경고 없음 (맞다는 보장은 아님)"


def _setting(report: Mapping) -> str:
    model = report["model_id"] or "모델 모름"
    if report["combo"]:
        model += f" ({report['combo']})"
    return f"설정: {model}, KV {report['kv'] or '모름'}"


def evidence_text(evidence: Sequence[Mapping], value: str | None = None,
                  indent: str = "  ") -> list[str]:
    """Evidence lines with their context, the line itself marked ">"; each line printable and
    cut to PRINT_MAX_CHARS (the line itself around `value`, the line before it to its end)."""
    out = []
    for e in evidence:
        width = len(str(e["context"][-1]["line"])) if e["context"] else len(str(e["line"]))
        for c in e["context"]:
            if c["line"] == e["line"]:
                mark, text = ">", _shown(c["text"], around=value)
            else:
                mark, text = " ", _shown(c["text"], tail=c["line"] < e["line"])
            out.append(f"{indent}{mark} {c['line']:>{width}} | {text}")
        out.append("")
    return out[:-1]


def evidence_count(result: Mapping) -> str:
    """"값이 든 줄 N개", or "값이 든 줄 총 N개 중 처음 k개" when only the first k are shown."""
    shown = len(result["evidence"])
    total = result.get("evidence_total", shown)
    return (f"값이 든 줄 총 {total:,}개 중 처음 {shown}개" if total > shown
            else f"값이 든 줄 {total:,}개")


def _answer_line(result: Mapping) -> str:
    if result["extracted"] is not None:
        value = f" → 값 {result['extracted']}"
    else:
        value = " → 값을 뽑지 못함" if result.get("unextracted") else ""
    return f"답 {json.dumps(_shown(result['output'].strip()), ensure_ascii=False)}{value}"


def report_lines(report: Mapping) -> list[str]:
    """What ask prints for a report of ask() or ask_split()."""
    if report["mode"] == "split":
        return _split_lines(report)
    lines = [f"질문: {_shown(report['question'])} (종류: {report['kind']}, {report['scenario']})",
             f"{_setting(report)}, 프롬프트 {report['prompt_tokens']:,}토큰",
             f"답: {_shown(report['output'].strip())}",
             f"뽑은 값: {report['extracted'] if report['extracted'] is not None else '없음'}",
             f"확신도: {_conf_text(report['confidence'])} ({CONF_THRESHOLD} 이하면 확신 낮음)",
             "확인:"]
    lines += [f"  {t}" for t in stage_texts(report)]
    lines.append(f"판정: {_state(report)}")
    if report["evidence"]:
        lines.append(f"근거 줄 ({evidence_count(report)}와 앞뒤 한 줄, '>'가 그 줄):")
        lines += evidence_text(report["evidence"], report["extracted"])
    if report["guidance"]:
        lines.append("경고 뒤 할 일 (순서대로):")
        lines += [f"  {g}" for g in report["guidance"]]
    return lines


def _split_lines(report: Mapping) -> list[str]:
    pieces = report["pieces"]
    lines = [f"질문: {_shown(report['question'])} (종류: {report['kind']}, {report['scenario']})",
             _setting(report),
             f"나눠 묻기: 조각 {len(pieces)}개 (조각마다 {report['max_piece_tokens']:,}토큰 이하, "
             f"앞 조각과 {report['min_overlap_tokens']:,}토큰 이상 겹침)"]
    for p in pieces:
        flags = [w for w, on in (("문서에 없음", p["absent"]), ("확신 낮음", p["low_confidence"]))
                 if on]
        head = (f"  조각 {p['index']} (줄 {p['first_line']:,}–{p['last_line']:,}, "
                f"{p['tokens']:,}토큰): ")
        what = _answer_line(p) if answered(p) else "거절"
        warn = f" · 경고: {', '.join(flags)}" if flags else ""
        lines_at = ""
        if p["evidence"]:
            numbers = ", ".join(format(e["line"], ",") for e in p["evidence"])
            lines_at = f" · 근거 줄 {numbers} ({evidence_count(p)})"
        lines.append(f"{head}{what} · 확신도 {_conf_text(p['confidence'])}{warn}{lines_at}")
    if any(p.get("unextracted") for p in pieces):
        lines.append(f"값을 뽑지 못한 답: {EXTRACT_LIMITS} — 답을 직접 확인하세요")
    lines.append(f"묶음 판정: {report['verdict_text']}")
    if report["verdict"] == DIFFER:
        for a in report["answers"]:
            conf = "확률 없음" if a["confidence"] is None else f"{a['confidence']:.3f}"
            lines.append(f"  {_shown(a['answer'])} (확신도 {conf}, 조각 "
                         f"{', '.join(map(str, a['pieces']))})")
    lines.append(f"주의: {report['note']}")
    return lines
