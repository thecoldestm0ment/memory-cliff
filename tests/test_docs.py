"""Guards on docs/runbook.md and docs/preregistration.md (Task 14).

The runbook is followed by hand on the GPU server, with no AI agent there: its commands must
parse with the CLI at HEAD, the messages it quotes must be the code's own, and the strings
the two-pair server setup depends on must be present. Some phrases must not come back."""
from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

import pytest

from memcliff import cli

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
RUNBOOK = (DOCS / "runbook.md").read_text(encoding="utf-8")
PREREG = (DOCS / "preregistration.md").read_text(encoding="utf-8")
DESIGN = (DOCS / "design.md").read_text(encoding="utf-8")
PREREG_BODY = PREREG.split("\n## 변경 기록", 1)[0]      # everything before the change log

RUNBOOK_NEEDS = ['conda activate "$PWD/.venv"', "CUDA_ARCHITECTURES=70", "placement-check",
                 "--gpus 0,1", "--gpus 2,3", "--port 8091", "setup_server_env.sh",
                 "memory-curve --combo C1 --gpu 2 --port 8092", "unset CUDA_VISIBLE_DEVICES",
                 # code review 2026-11-17 (Task 20)
                 "export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost",
                 "placement-check --combo C1 --kv q4_0-q4_0 --gpus 0,1 --port 8090",
                 "$ free -g", "--allow-reduced-ctx", "--request-timeout",
                 # design 12-D (Task 21): the core phases, one `run --phases` command per pair
                 "run --phases 1 --gpus 0,1 --port 8090", "run --phases 2,3 --gpus 2,3 --port 8091",
                 "placement_C1_gpus0-1/placement.json"]
PREREG_NEEDS = ["-sm layer", "V100", "49", "UUID", "부호 뒤집기", "외삽"]
# the confirmatory tests are three (H2, H3, H4, design 12-B): no document may count four
FORBIDDEN_IN_DOCS = ["확증 가설 4개", "검정 4개"]
# messages the runbook quotes, as they appear in the code (constant parts only)
QUOTED_MESSAGES = [
    "is in use (pair B uses --port 8091)",
    "CUDA_VISIBLE_DEVICES is set in this shell; unset it:",
    "another memcliff command is writing",
    "(the same phase on both pairs?); nothing was started here",
    "several GPUs are visible: pass",
    'git is not on PATH: activate the conda env first (conda activate "$PWD/.venv")',
    "were built by an older generator",
    "interrupted; run the same command again to resume",
    "placement check OK: send",
    "placement check FAILED: stop here and send placement.json home",
    "could not be read (cut off when the sampler stopped)",
    "llama-server did not start",
    "llama-server ran out of memory during the run at ctx",
    "STOP: kv_mismatch in",
    "another job folder of this --run-id has a kv_mismatch line",
    "move the curve, its job_meta and its logs aside",
    'points recorded "ok", "oom" or "kv_mismatch" whose long request did not end in "error" are '
    'kept; the others are measured',
    "already complete",
    "summary of run --phases",
    "did not run:",
    "stopped:",
    "could not check:",
    "could not check whether it is complete",
    'this point is recorded as "error" and the curve goes on',
    "no line matched FALLBACK_RE",
    "and is resumed at commit",
    "going on without the lock",
    "is not committed, or differs from the committed version",
    "other processes are using",
    "was started with a different",
    "tasks this command needs are not in",
    "the llama.cpp build is a CUDA build (GGML_CUDA=ON) but nvidia-smi",
    "the CUDA build has GGML_CUDA_FA=",
    "n_ctx mismatch",
    "check OK",
    "check FAILED",
    "copy check PASSED",
    "could not read the GPU compute capability; set CUDA_ARCHITECTURES (V100: 70)",
    "git not found. Activate the conda env first",
    "nvcc (the CUDA compiler) was not found",
    "already exists. Pass --update",
    "conda not found on PATH",
]


def _code_texts() -> list[str]:
    """Every string literal of the memcliff modules (adjacent literals joined by the parser,
    f-string fields as {}) and the text of every script."""
    texts = []
    for path in sorted((ROOT / "memcliff").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.JoinedStr):
                texts.append("".join(v.value if isinstance(v, ast.Constant) else "{}"
                                     for v in node.values))
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                texts.append(node.value)
    texts += [p.read_text(encoding="utf-8") for p in sorted((ROOT / "scripts").glob("*.sh"))]
    return texts


def _runbook_commands() -> list[str]:
    """The `$ ...` command lines of the runbook's code blocks, prompt removed."""
    return [line[2:].strip() for line in RUNBOOK.splitlines() if line.startswith("$ ")]


def _words(command: str) -> list[str]:
    """Words of one shell command up to a comment, pipe, redirection or `&&`."""
    words = []
    for w in shlex.split(command, comments=True):
        if w in ("|", "&&", "&", ";") or w.startswith((">", "2>", "<")):
            break
        words.append(w)
    return words


@pytest.mark.parametrize("needed", RUNBOOK_NEEDS)
def test_runbook_has(needed):
    assert needed in RUNBOOK


def test_runbook_has_no_sudo():
    assert "sudo" not in RUNBOOK


@pytest.mark.parametrize("needed", PREREG_NEEDS)
def test_preregistration_has(needed):
    assert needed in PREREG


@pytest.mark.parametrize("doc", sorted(DOCS.glob("*.md")), ids=lambda p: p.name)
def test_no_document_counts_four_confirmatory_tests(doc):
    text = doc.read_text(encoding="utf-8")
    assert [p for p in FORBIDDEN_IN_DOCS if p in text] == []


def test_runbook_never_stops_every_llama_server():
    # two pairs run at once: a pkill without the port would stop the other pair's server too
    lines = [line for line in RUNBOOK.splitlines() if "pkill" in line]
    assert lines and all("--port 809" in line for line in lines)
    assert "pkill -u $USER -f llama-server" not in RUNBOOK


@pytest.mark.parametrize("doc", ["runbook.md", "preregistration.md"])
def test_no_exported_cuda_visible_devices(doc):
    # --gpus selects the GPUs; a shell CUDA_VISIBLE_DEVICES is refused by the commands
    text = (DOCS / doc).read_text(encoding="utf-8")
    assert not re.search(r"export\b[^\n]*CUDA_VISIBLE_DEVICES", text)


def test_preregistration_one_meaning_of_slot():
    # "칸" is the slot (위치, 반복); a (combo, KV, length) without data is a "메모리 부족 길이"
    assert "메모리 부족 칸" not in PREREG_BODY
    assert "메모리 부족 길이" in PREREG_BODY


def test_preregistration_claims_match_the_tests():
    assert "| H2 4비트 압축은 성공률을 낮춘다 |" in PREREG
    assert "| H3 압축은 무작위 값을 더 크게 해친다 |" in PREREG
    for gone in ("압축이 절벽을 당긴다", "무작위부터 잊는다", "무작위성이 원인", "공식 안내가 맞다",
                 "2²⁵가지"):
        assert gone not in PREREG_BODY
    assert PREREG_BODY.count("공식 안내와 어긋나는 증거를 찾지 못함") >= 2     # 2절 H2, 4-1
    assert "49자 이상이면 `wrong_value`" in PREREG


def test_runbook_runs_every_condition_at_full_ctx():
    # code review 2026-11-17: a trial at a reduced server ctx pairs with nothing measured at
    # 131072 (H2/H3), so no runbook command turns the old ladder on; the runbook says why
    commands = _runbook_commands()
    assert [c for c in commands if "--allow-reduced-ctx" in c or "--retry-oom" in c] == []
    assert "**이 순서서에서 쓰지 않는다.**" in RUNBOOK
    # every shell setup line keeps the calls to 127.0.0.1 off a proxy
    setup = [c for c in commands if c.startswith("cd ~/memory-cliff && conda activate")]
    assert len(setup) == 3 and all("export no_proxy=127.0.0.1,localhost" in c for c in setup)


def test_runbook_follows_the_12c_plan():
    # design 12-C: phase 6 (S4) is gone; q4_0-q4_0 of the reproducibility check runs on one GPU
    assert "--phase 6" not in RUNBOOK
    assert "rerun-subset --kvs f16-f16 --gpus 0,1" in RUNBOOK
    assert "rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093" in RUNBOOK
    # Task 22: pair B ends first; its GPUs take the C1 curve and the one-GPU rerun at once,
    # the same-pair rerun waits for pair A (each on its own port: pair A keeps 8090)
    assert "rerun-subset --kvs f16-f16 --gpus 0,1 --port 8090" in RUNBOOK
    assert "--gpu 0" not in RUNBOOK.replace("e.g. --gpu 0", "")
    assert "--gpus 0 " not in RUNBOOK


def _section(text: str, heading: str) -> str:
    """The body of the `## <heading>...` section, up to the next `## ` heading."""
    return text.split(f"\n## {heading}", 1)[1].split("\n## ", 1)[0]


def test_runbook_runs_each_pairs_phase_list_with_one_command():
    # design 12-D: the core phases first, split over the pairs (A: 1; B: 2, 3), each pair's
    # list with one `run --phases` command so the GPUs do not idle between phases; then the
    # memory curve and the reproducibility check; then the optional tiers 4-9 as a separate
    # run, in their fixed order, as far as the remaining time allows (never by results). The
    # whole experiment is capped at 80 hours, planned within about 72; an optional tier still
    # running at 80 hours is stopped with kill -INT (the same command would resume it)
    runs = [c for c in _runbook_commands() if "python -m memcliff run " in c]
    assert len(runs) >= 4 and all("--phases" in _words(c) for c in runs)
    assert all("--phase" not in _words(c) for c in runs)
    step9 = _section(RUNBOOK, "9단계")
    for phrase in ("80시간", "kill -INT", "already complete", "--phases 1", "--phases 2,3",
                   "22~58시간"):
        assert phrase in step9, phrase
    optional = _section(RUNBOOK, "12단계")
    for phrase in ("80시간", "72시간", "kill -INT", "4 → 5 → 6 → 7 → 8 → 9", "남은 시간",
                   "결과", "--phases 4", "메모리 곡선", "재현성"):
        assert phrase in optional, phrase
    order = [RUNBOOK.index(f"\n## {n}단계") for n in (9, 10, 11, 12, 13)]
    assert order == sorted(order)          # core, memory curve, reproducibility, optional, bundle
    for gone in ("1 → 5", "2 → 4 → 3", "4,200", "--phases 2,3,4"):   # 12-C and earlier drafts
        assert gone not in RUNBOOK, gone


def test_preregistration_fixes_the_time_rules():
    # design 12-D: the cap, the core phases and the optional tiers, the cutting rule fixed
    # before the experiment, the conditions not run, the 8-bit pairs across the two GPU pairs,
    # and a change-log line
    for phrase in ("80시간", "72시간", "핵심", "추가 단계", "자르는 규칙", "하지 않는",
                   "run --phases", "4 → 5 → 6 → 7 → 8 → 9", "두 쌍에 걸친 짝"):
        assert phrase in PREREG_BODY, phrase
    assert "1 → 5" not in PREREG_BODY and "2 → 4 → 3" not in PREREG_BODY
    log = PREREG.split("\n## 변경 기록", 1)[1]
    assert "Task 21" in log and "12-D" in log


# Task 23 (user decision 2026-11-17): the core phases, the C1 memory curve and the
# reproducibility check run to the end even past 80 hours; the cap cuts the optional tiers only
EIGHTY_HOUR_RULE = "80시간을 넘더라도 끝까지 돌린다"
EIGHTY_HOUR_CAP = "80시간 상한은 추가 단계(4~9)만 자른다"


def test_eighty_hour_rule_everywhere():
    places = {"preregistration 1-3": PREREG_BODY.split("### 1-3.", 1)[1].split("\n## ", 1)[0],
              "design 6-1-1": DESIGN.split("### 6-1-1.", 1)[1].split("\n### ", 1)[0],
              "design 12-D": _section(DESIGN, "12-D"),
              "runbook 9": _section(RUNBOOK, "9단계"), "runbook 12": _section(RUNBOOK, "12단계")}
    for name, text in places.items():
        assert EIGHTY_HOUR_RULE in text, name
        assert EIGHTY_HOUR_CAP in text, name
    for name, text in places.items():
        if name != "runbook 12":
            assert "71시간" in text, name
    for doc in (PREREG, DESIGN, RUNBOOK):        # the old claim, with no rule if it fails
        assert "핵심 단계는 먼저 돌므로 그 전에 끝나 있다" not in doc
    log = PREREG.split("\n## 변경 기록", 1)[1]
    assert "Task 23" in log and EIGHTY_HOUR_CAP.split("(")[0] in log


def test_preregistration_h1_count_and_rerun_command():
    # h1_all counts the C1 curves of the core phases only; the one-GPU rerun is the runbook's
    tests = PREREG_BODY.split("### 4-1.", 1)[1].split("\n### ", 1)[0]
    assert "핵심 단계(1·2·3) 자료의 C1 곡선" in tests and "14개" in tests
    assert "rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093" in PREREG_BODY
    assert "rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093" in RUNBOOK
    assert "rerun-subset --kvs q4_0-q4_0 --gpus 0`" not in PREREG_BODY
    assert "C1은 항상" in PREREG_BODY.split("### 1-1.", 1)[0]


# Task 23: sha256 prefixes of the task files built at home with the same code, llama.cpp
# b12342 and GGUFs; the server's gen-tasks output must show the same (S6 and llama31-8b-q8 are
# not compared). A change to the task-generation path makes these values void.
HOME_TASK_HASHES = {
    "llama31-8b-q4km": {"S1": "e065adc4ee423526", "S2": "f3aeec038850eb88",
                        "S3": "a0895d8725423f92", "S3c": "a3ea3c35cd5e9e7b"},
    "gemma3-12b-q4km": {"S1": "8cda60784b8578dd", "S2": "ec99b1a7d7fe9d61",
                        "S3": "76496a0746fa755e"},
}


def test_runbook_lists_the_home_task_hashes():
    step5 = _section(RUNBOOK, "5단계")
    for model, hashes in HOME_TASK_HASHES.items():
        for sc, sha in hashes.items():
            row = f"| `{model}` | {sc} | `{sha}` |"
            assert row in step5, row
    assert len(re.findall(r"`[0-9a-f]{16}`", step5)) == 7
    for phrase in ("b12342", "sha256", "다르면 멈추고", "S6", "llama31-8b-q8"):
        assert phrase in step5, phrase
    # the line the comparison reads is gen-tasks' own
    assert any("tasks, sha256 {}, " in t for t in _code_texts())
    assert "200 tasks, sha256 " in step5


def test_design_follows_12d():
    order = DESIGN.split("### 6-1-1.", 1)[1].split("\n### ", 1)[0]
    scale = DESIGN.split("### 6-6.", 1)[1].split("\n### ", 1)[0]
    assert "12-D" in order and "12-D" in scale and "--phases" in order
    assert "2,800" in scale and "5,800" in scale        # the core and all nine phases
    assert "80시간" in order and "80시간" in _section(DESIGN, "12-D")
    # Task 20: the main run never steps the server ctx down (only --allow-reduced-ctx does)
    risks = _section(DESIGN, "10.")
    assert "--allow-reduced-ctx" in risks and "131,072" in risks


def test_preregistration_is_an_analysis_plan_with_an_appendix():
    # design 12-C: core (sections 1-5) and an appendix of data handling and operational rules
    assert "사전 분석 계획" in PREREG_BODY
    assert "부록 A. 데이터 처리" in PREREG_BODY


def test_design_hypothesis_labels():
    assert "| H2 4비트 압축은 성공률을 낮춘다 |" in DESIGN
    assert "| H3 압축은 무작위 값을 더 크게 해친다 |" in DESIGN


@pytest.mark.parametrize("message", QUOTED_MESSAGES)
def test_runbook_quotes_the_code(message):
    assert message in RUNBOOK, "the runbook should quote it"
    assert any(message in t for t in _code_texts()), "no longer in the code: update the runbook"


def _shown_messages() -> list[str]:
    """`error: ...` / `warning: ...` lines of the runbook's ```text blocks, prefix removed."""
    shown, in_text = [], False
    for line in RUNBOOK.splitlines():
        if line.startswith("```"):
            in_text = line.strip() == "```text"
        elif in_text and line.startswith(("error: ", "warning: ")):
            shown.append(line.split(": ", 1)[1])
    return shown


def test_runbook_full_messages_match_the_code():
    # a message shown whole must be one of the code's messages, its {fields} filled in
    templates = [re.compile(re.escape(t).replace(re.escape("{}"), ".+"))
                 for t in _code_texts() if "\n" not in t]
    shown = _shown_messages()
    assert len(shown) >= 4
    for message in shown:
        assert any(t.fullmatch(message) for t in templates), message


def test_runbook_memcliff_commands_parse():
    commands = [c for c in _runbook_commands() if "python -m memcliff" in c]
    assert len(commands) >= 20
    parser = cli._parser()
    for command in commands:
        words = _words(command)
        args = words[words.index("memcliff") + 1:]
        if not args or args[0] in ("--help", "-h"):
            continue
        try:
            parser.parse_args(args)
        except SystemExit:
            pytest.fail(f"the runbook command does not parse: {command}")


def test_runbook_home_verifier_step():
    # the home step of the answer checks (docs/verifier_plan.md): the commit is tagged before
    # the post-hoc data is read (the tag exists; batch 3 is not test data of the answer
    # checks); the bundles go to results/run_post, run_rot, run_rep2 (their
    # tasks manifests not unpacked); tasks_rep2 is home's, checked by sha256; then the commands
    step = _section(RUNBOOK, "16단계 (집)")
    for phrase in ("사후 데이터를 읽기 전에 이 커밋을 태그로 고정한다", "git tag verifier-frozen",
                   "이 태그는 이미 `e3eacec`에 있고", "3차 사후 탐색(`run_post3`, `run_rep3`, "
                   "`run_rep4`)은 확인 도우미의 시험 데이터가 아니다",
                   "results/run_post", "results/run_rot", "results/run_rep2", "tasks_rep2",
                   "sha256sum tasks_rep2/gemma3-12b-q4km/S1.jsonl", "6584267ac372b6b9",
                   "일부 run만 — 잠정", "`missing`", "run_post/phase15",
                   "`run_post` 단계 10·11·15·16"):
        assert phrase in step, phrase
    assert step.index("git tag verifier-frozen") < step.index("tar xzf")
    for line in step.splitlines():
        if line.startswith("$ tar xzf "):
            run = line.rsplit("memcliff_", 1)[1].split(".tar.gz", 1)[0]
            assert line.endswith(f".tar.gz results/{run}"), line      # results only
    commands = [line[len("$ python -m memcliff "):] for line in step.splitlines()
                if line.startswith("$ python -m memcliff ")]
    parsed = [cli._parser().parse_args(shlex.split(c)) for c in commands]
    assert [a.command for a in parsed] == ["analyze-verify", "export-demo", "ask", "ask"]
    assert parsed[0].run is None and parsed[0].reference is None      # the defaults
    assert parsed[1].run == [("run1", "tasks"), ("run_post", "tasks"), ("run_rot", "tasks"),
                             ("run_rep2", "tasks_rep2")]
    assert parsed[1].out == "demo_posthoc/data.js"          # the committed demo/data.js stays
    assert (parsed[2].model_id, parsed[2].kv.label, parsed[2].url) == (
        "llama31-8b-q4km", "q4_0-q4_0", None)
    assert parsed[3].url == "http://127.0.0.1:8090" and parsed[3].split
    # the step order of the runbook: after step 14, before the resume notes
    assert RUNBOOK.index("\n## 14단계") < RUNBOOK.index("\n## 16단계 (집)") < RUNBOOK.index(
        "\n## 중단된 뒤 이어서 하기")


def test_runbook_script_options_exist():
    for command in _runbook_commands():
        words = _words(command)
        scripts = [w for w in words if w.startswith("scripts/") and w.endswith(".sh")]
        if not scripts:
            continue
        text = (ROOT / scripts[0]).read_text(encoding="utf-8")
        for w in words[words.index(scripts[0]) + 1:]:
            if w == "--":
                break
            if w.startswith("--"):
                assert f"{w})" in text, f"{scripts[0]} has no option {w}: {command}"
