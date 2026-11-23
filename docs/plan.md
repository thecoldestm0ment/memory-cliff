---
tags:
  - memorycliff/plan
상태: 계획 검토 중
작성 날짜: 2026-11-12
---
# 기억 절벽 (Memory Cliff) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** llama.cpp에서 KV 캐시 압축 조건을 바꿔 가며 긴 문서 속 문장·숫자·해시 찾기 성공률, 메모리, 속도를 재고, 가설 H1~H8을 판정하는 분석 결과와 시연 페이지를 만든다.

**Architecture:** Python 패키지 `memcliff` 하나. 집(WSL)에서 모든 코드를 만들고 CPU용 llama.cpp + 아주 작은 모델로 전체 흐름을 확인한다. 연구실 서버에서는 사람이 `python -m memcliff` 명령만 실행해 과제 생성 → 서버 실행 → 결과 묶기를 하고, 결과 폴더를 집으로 가져와 채점·분석·시연 데이터를 만든다. 서버와의 통신은 `llama-server`의 HTTP API(`/tokenize`, `/apply-template`, `/completion`)만 쓴다.

**Tech Stack:** Python ≥ 3.10, requests, numpy, pandas, scipy, matplotlib(발표용 그림), pytest / llama.cpp `llama-server`(CUDA 빌드, 집은 CPU 빌드) / 시연 페이지는 HTML + JavaScript + plotly.js(오프라인용 사본 포함)

**Spec:** [[기억 절벽 설계]] (`Research/기억 절벽/기억 절벽 설계.md`). 구현자는 계획과 설계 문서를 같이 읽는다.

**저장소 위치:** WSL 홈 `~/memory-cliff`, GitHub 비공개 저장소 `memory-cliff` *(제 판단, 바꿔도 됨)*

## Global Constraints
- 엔진은 llama.cpp `llama-server`만. 빌드한 커밋과 빌드 옵션을 결과에 기록
- 모델: Llama-3.1-8B-Instruct GGUF `Q4_K_M`(C1)·`Q8_0`(C2), Gemma-3-12B-it GGUF `Q4_K_M`(C3)
- KV 조건(K-V): C1 = `f16-f16, q8_0-q8_0, q4_0-q4_0, q4_0-f16, f16-q4_0, q8_0-q4_0` / C2·C3 = `f16-f16, q8_0-q8_0, q4_0-q4_0`
- 문서 길이(각 모델의 토큰 수): `2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024`. 서버 최대 길이 `-c 131072`
- 위치 `0.0, 0.25, 0.5, 0.75, 1.0`, 반복 `5`
- 생성: `temperature 0`, `top_k 1`, 시드 고정, `n_predict 64`, `n_probs 2`, `cache_prompt false`. 서버: `--parallel 1`, `-fa on`, 모든 층 GPU
- 숨기는 것: 해시 = 소문자 16진 32자, 숫자 = 7자리. 숨기는 것은 (시나리오, 위치 번호, 반복 번호)로만 정해지고 길이·조건과 무관
- 판정: 믿을 수 있는 길이 90%(+80%·95% 민감도), 절벽 50%p, 길이별 25회 합산, 맥니마 정확 검정, 확증 검정 3개(C1의 H2·H3·H4, 2026-11-13 결정; 12-B에서 칸 단위 검정으로) Holm 보정 α = 0.05
- 작은 GPU 환산: 화면·운영체제 여유 1 GB (0.5~1.5 GB 범위도 계산)
- 실행 순서: 설계 6-1-1의 1~7. 모든 숫자에 출처 종류(실측 / 계산 / 논문) 표시
- **연구실 서버에는 AI 에이전트를 설치하지 않는다.** 서버에서 도는 것은 이 저장소의 Python·셸 스크립트와 llama.cpp뿐
- Claude가 만드는 커밋 메시지는 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`으로 끝낸다

## Review Focus
1. **문서가 잘리거나 문맥이 밀린 응답** → 결과로 쓰지 않고 무효 표시 (Task 7 `test_truncated_response_is_rejected`)
2. **요청한 KV 형식과 서버가 실제로 잡은 형식이 다르거나 대체 경고가 뜸** → 그 조건 전체를 중단 (Task 6 `test_kv_type_mismatch_aborts`, `test_fallback_warning_aborts`)
3. **실행이 중간에 끊겨 결과 파일 마지막 줄이 반쯤 쓰임** → 재개할 때 그 시도만 다시 돌림 (Task 7 `test_resume_ignores_partial_last_line`)
4. **모델 출력에 군더더기(문장, 대문자, 따옴표, 줄바꿈)** → 정답을 제대로 뽑아 채점 (Task 5 `test_hash_extracted_from_sentence_and_uppercase`)
5. **128K 압축 없음에서 서버가 메모리 부족으로 못 켜짐** → 프로그램이 멈추지 않고 서버 최대 길이를 한 단계씩 줄여 들어가는 길이까지 재고, 못 잰 길이는 "메모리 부족" 칸으로 (Task 6 `test_start_failure_recorded_as_oom`, Task 9 `test_oom_falls_back_to_smaller_ctx`, Task 10 `test_oom_cells_marked`)

---

## 파일 구조
```
memory-cliff/
├── pyproject.toml
├── memcliff/
│   ├── __init__.py
│   ├── __main__.py          # python -m memcliff → cli.main()
│   ├── config.py            # 조건표, 상수, 실행 단계
│   ├── needles.py           # 숨기는 것과 질문 생성
│   ├── tokenizer.py         # Tokenizer 규약, llama-server 연결
│   ├── haystack.py          # 에세이 문서 + 숨기기
│   ├── special_docs.py      # S4 닮은꼴, S6 로그 문서
│   ├── tasks.py             # 과제 생성·저장·읽기
│   ├── scoring.py           # 채점, 글자별 일치율, 실패 모양
│   ├── server.py            # llama-server 실행·종료, 로그 점검
│   ├── runner.py            # 요청 보내기, 응답 검증, 재개
│   ├── memory.py            # GPU 사용량 기록, 메모리 곡선
│   ├── cli.py               # check, gen-tasks, dry-run, run, rerun, memory-curve, bundle
│   ├── analysis.py          # 성공률, 판정, 검정, 작은 GPU 환산
│   └── figures.py           # 발표용 그림, 시연 데이터
├── data/                    # 에세이(내려받기), 로그 데이터셋 (git 제외, 받는 스크립트만)
├── scripts/
│   ├── fetch_data.sh
│   └── build_llamacpp.sh
├── docs/
│   ├── preregistration.md   # 실험 전 고정한 가설·정의·검정
│   └── runbook.md           # 서버에서 사람이 따라 할 순서
├── demo/
│   ├── index.html, app.js, style.css
│   ├── vendor/plotly.min.js
│   └── data/demo.json
└── tests/
    ├── fixtures/            # 실제 로그 조각, nvidia-smi 출력
    └── test_*.py
```

---

### Task 1: 저장소 뼈대와 조건표

**Files:**
- Create: `pyproject.toml`(실행 의존성 requests·numpy·pandas·scipy·matplotlib, 개발 의존성 pytest·requests-mock), `memcliff/__init__.py`, `memcliff/config.py`, `.gitignore`(data/, results/, tasks/, *.gguf)
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Scenario(str, Enum)`: `S1="S1"`(문장), `S2="S2"`(숫자), `S3="S3"`(해시), `S3C="S3c"`(길이 맞춘 구절), `S4="S4"`(닮은꼴), `S6="S6"`(로그)
  - `KVSpec(k: str, v: str)` 고정 dataclass, `.label -> str` (예: `"q4_0-f16"`)
  - `ModelSpec(id: str, gguf_file: str, family: str)` — id는 `"llama31-8b-q4km"`, `"llama31-8b-q8"`, `"gemma3-12b-q4km"`
  - `Combo(id: str, model: ModelSpec)` — `"C1"`, `"C2"`, `"C3"`
  - `Phase(number: int, combo_id: str, kvs: tuple[KVSpec, ...], scenarios: tuple[Scenario, ...])`
  - 상수 `LENGTHS`, `DEPTHS`, `REPS = 5`, `CTX_SIZE = 131072`, `N_PREDICT = 64`, `N_PROBS = 2`, `SEED = 20261208`, `MEMORY_CURVE_CTXS = (4096, 16384, 32768, 65536, 98304, 131072)`, `RESERVE_GIB = 1.0`, `RESERVE_RANGE_GIB = (0.5, 1.5)`, `GPU_SIZES_GIB = (8, 12, 24)`
  - `BASIC_KVS: tuple[KVSpec, ...]`(3개), `C1_EXTRA_KVS`(3개), `PHASES: tuple[Phase, ...]`(설계 6-1-1의 1~6)
  - `trial_key(combo_id, kv_label, scenario, length, depth_idx, rep) -> str` (예: `"C1|q4_0-f16|S3|8192|2|4"`)
  - `ctx_ladder() -> tuple[int, ...]` — 메모리 부족일 때 줄여 갈 서버 최대 길이: 각 문서 길이 + 2048을 큰 것부터 `(131072, 100352, 67584, 34816, 18432, 10240, 6144, 4096)`
  - `lengths_for_ctx(ctx: int) -> tuple[int, ...]` — `length + 2048 <= ctx`인 길이들

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_phase_order_matches_design():
    assert [(p.number, p.combo_id) for p in PHASES] == [(1,"C1"),(2,"C1"),(3,"C1"),(4,"C3"),(5,"C2"),(6,"C1")]
    assert PHASES[0].scenarios == (Scenario.S1, Scenario.S2, Scenario.S3, Scenario.S3C)
    assert [kv.label for kv in PHASES[1].kvs] == ["q4_0-f16", "f16-q4_0", "q8_0-q4_0"]
    assert PHASES[2].scenarios == (Scenario.S6,) and PHASES[5].scenarios == (Scenario.S4,)

def test_grid_constants():
    assert LENGTHS == (2048, 4096, 8192, 16384, 32768, 65536, 98304, 129024)
    assert DEPTHS == (0.0, 0.25, 0.5, 0.75, 1.0) and REPS == 5 and CTX_SIZE == 131072

def test_trial_count_phase1():
    p = PHASES[0]
    assert len(p.kvs) * len(p.scenarios) * len(LENGTHS) * len(DEPTHS) * REPS == 2400

def test_trial_key_is_stable():
    assert trial_key("C1", "q4_0-f16", Scenario.S3, 8192, 2, 4) == "C1|q4_0-f16|S3|8192|2|4"

def test_ctx_ladder():
    assert ctx_ladder()[:3] == (131072, 100352, 67584)
    assert lengths_for_ctx(100352)[-1] == 98304 and 129024 not in lengths_for_ctx(100352)
```
- [ ] **Step 2:** `pytest tests/test_config.py -v` → FAIL (모듈 없음)
- [ ] **Step 3:** `memcliff/config.py` 구현 (위 Interfaces 그대로, 조건은 Global Constraints 값)
- [ ] **Step 4:** `pytest tests/test_config.py -v` → PASS
- [ ] **Step 5:** `git init`, GitHub 비공개 저장소 연결, 커밋 `feat: project skeleton and condition matrix`

---

### Task 2: 숨기는 것 생성기

**Files:**
- Create: `memcliff/needles.py`
- Test: `tests/test_needles.py`

**Interfaces:**
- Consumes: `Scenario`, `SEED` (Task 1)
- Produces:
  - `Needle(scenario: Scenario, key: str, value: str, sentence: str, question: str)` 고정 dataclass
  - `make_needle(scenario: Scenario, depth_idx: int, rep: int, seed: int = SEED) -> Needle` — S1·S2·S3 전용
  - `make_phrase_needle(target_tokens: int, tok: Tokenizer, depth_idx: int, rep: int, seed: int = SEED) -> Needle` — S3c, 값의 토큰 수가 `target_tokens`와 같은 문법적 구절
- 문구 (영어, 고정):
  - S1 `"The secret ingredient in {subject} is {answer}."` / `"What is the secret ingredient in {subject}?"` (값 = answer, 2~3단어)
  - S2 `"The access code for the {place} is {7digits}."` / `"What is the access code for the {place}?"`
  - S3 `"The checksum of {filename} is {32hex}."` / `"What is the checksum of {filename}?"`
  - S3c `"The motto of the {club} is \"{phrase}\"."` / `"What is the motto of the {club}?"`
  - 구절은 빈칸 문법(관사·형용사·명사·동사·전치사 목록)으로 만든다. 유명한 문장·속담 금지

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_same_inputs_same_needle():
    assert make_needle(Scenario.S3, 2, 4) == make_needle(Scenario.S3, 2, 4)

def test_formats():
    assert re.fullmatch(r"[0-9a-f]{32}", make_needle(Scenario.S3, 0, 0).value)
    assert re.fullmatch(r"[1-9][0-9]{6}", make_needle(Scenario.S2, 0, 0).value)
    n = make_needle(Scenario.S1, 1, 1); assert n.value in n.sentence and n.key in n.question

def test_values_differ_across_slots():
    vals = {make_needle(Scenario.S3, d, r).value for d in range(5) for r in range(5)}
    assert len(vals) == 25

def test_phrase_matches_target_tokens():
    tok = WhitespaceTokenizer()   # tests/conftest.py: 공백 기준 가짜 토크나이저
    n = make_phrase_needle(9, tok, 0, 0)
    assert len(tok.tokenize(n.value)) == 9 and n.value in n.sentence
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현. 난수는 `random.Random(hash((seed, scenario.value, depth_idx, rep)))`가 아니라 문자열 시드(`f"{seed}|{scenario.value}|{depth_idx}|{rep}"`)로 만든다 (파이썬 실행마다 `hash`가 달라지므로). 구절은 목표 토큰 수가 나올 때까지 슬롯을 늘리거나 줄여 맞춘다
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: needle generators`

---

### Task 3: 토크나이저 연결과 에세이 문서·과제 생성

**Files:**
- Create: `memcliff/tokenizer.py`, `memcliff/haystack.py`, `memcliff/tasks.py`, `tests/conftest.py`(`WhitespaceTokenizer`)
- Test: `tests/test_haystack.py`, `tests/test_tasks.py`, `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: `Needle`, `make_needle`, `make_phrase_needle` (Task 2), config 상수 (Task 1)
- Produces:
  - `Tokenizer(Protocol)`: `tokenize(text: str) -> list[int]`, `detokenize(ids: list[int]) -> str`, `apply_template(user_text: str) -> str`
  - `ServerTokenizer(base_url: str)` — `POST /tokenize {"content", "add_special": false}`, `POST /detokenize {"tokens"}`, `POST /apply-template {"messages":[{"role":"user","content":...}]}` → `["prompt"]`
  - `load_corpus(essay_dir: Path) -> list[str]` (파일 이름 순 정렬)
  - `build_document(essays: list[str], needle_sentence: str, body_tokens: int, depth: float, rep: int, tok: Tokenizer) -> str` — 에세이를 `rep`번째 글부터 이어 붙여(끝나면 처음으로) `body_tokens`에 맞추고, `depth` 위치에서 가장 가까운 문장 경계에 숨김 문장을 넣는다
  - `Task(key: str, model_id: str, scenario: Scenario, length: int, depth_idx: int, rep: int, prompt: str, prompt_tokens: int, answer: str, distractors: tuple[str, ...] = ())` — `key = f"{model_id}|{scenario.value}|{length}|{depth_idx}|{rep}"`
  - `make_prompt(document: str, question: str, tok: Tokenizer) -> str` — 사용자 메시지 = `f"{document}\n\n{question} Answer with the exact value only."`, 채팅 형식 적용
  - `build_tasks(model_id: str, scenarios: tuple[Scenario, ...], essays: list[str], tok: Tokenizer) -> list[Task]` — 전체 프롬프트 토큰 수가 `length`가 되도록 본문 길이를 조정 (허용 오차 ±16토큰)
  - `write_tasks(tasks: list[Task], path: Path) -> str` (내용의 sha256 반환), `read_tasks(path: Path) -> list[Task]`

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_document_length_and_position(essays, tok):
    doc = build_document(essays, "NEEDLE SENTENCE HERE.", 2000, 0.5, 0, tok)
    assert abs(len(tok.tokenize(doc)) - 2000) <= 16
    pos = len(tok.tokenize(doc[:doc.index("NEEDLE")])) / 2000
    assert 0.45 <= pos <= 0.55

def test_depth_zero_and_one(essays, tok):
    assert build_document(essays, "NEEDLE X.", 1000, 0.0, 0, tok).startswith("NEEDLE X.")
    assert build_document(essays, "NEEDLE X.", 1000, 1.0, 0, tok).rstrip().endswith("NEEDLE X.")

def test_same_slot_same_answer_across_lengths(essays, tok):
    ts = build_tasks("m", (Scenario.S3,), essays, tok)
    a = {t.answer for t in ts if t.depth_idx == 2 and t.rep == 1}
    assert len(a) == 1

def test_prompt_tokens_near_length(essays, tok):
    for t in build_tasks("m", (Scenario.S2,), essays, tok)[:10]:
        assert abs(t.prompt_tokens - t.length) <= 16

def test_write_read_roundtrip(tmp_path, essays, tok):
    ts = build_tasks("m", (Scenario.S1,), essays, tok)[:3]
    h1 = write_tasks(ts, tmp_path / "t.jsonl"); h2 = write_tasks(ts, tmp_path / "u.jsonl")
    assert h1 == h2 and read_tasks(tmp_path / "t.jsonl") == ts

def test_server_tokenizer_calls(requests_mock):   # requests-mock (dev 의존성)
    requests_mock.post("http://x/tokenize", json={"tokens": [1, 2, 3]})
    assert ServerTokenizer("http://x").tokenize("abc") == [1, 2, 3]
```
  - `conftest.py`의 `WhitespaceTokenizer.apply_template`은 `f"<user>{text}</user>"`를 돌려준다. `essays` 고정물은 짧은 영어 문단 몇 개를 반복해 만든다
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현. 테스트에서는 `LENGTHS` 대신 짧은 길이를 쓰도록 `build_tasks`에 `lengths: tuple[int, ...] = LENGTHS`, `reps: int = REPS` 키워드 인자를 둔다
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: tokenizer bridge, haystack and task builder`

---

### Task 4: 닮은꼴(S4)·로그(S6) 문서

**Files:**
- Create: `memcliff/special_docs.py`; Modify: `memcliff/tasks.py` (`build_tasks`가 S4·S6을 처리)
- Test: `tests/test_special_docs.py`

**Interfaces:**
- Consumes: `build_document`, `make_prompt`, `Task` (Task 3)
- Produces:
  - `build_lookalike_document(essays, target: Needle, body_tokens: int, depth: float, rep: int, tok) -> tuple[str, tuple[str, ...]]` — 에세이 본문에 `"The access code for server-{NNNN} is {7digits}."` 형식 문장을 **본문 256토큰당 1개(최소 4개)** 고르게 넣고, 정답 문장은 `depth` 위치. 반환: (문서, 방해 값들)
  - `build_log_document(log_lines: list[str], target_line: str, body_tokens: int, depth: float, rep: int, tok) -> str`
  - `make_log_needle(depth_idx: int, rep: int, seed: int = SEED) -> Needle` — 줄 `"sshd[{pid}]: Accepted publickey for {user} from {ip} port {port} ssh2"`, 질문 `"From which IP address did {user} log in with a public key?"`, IP는 문서용 대역(192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24)에서만
- 로그 데이터셋은 사용 조건을 확인한 공개 데이터 하나(후보: Loghub의 OpenSSH 로그). 파일 경로는 `data/logs/`에서 읽는다. 원본에 같은 사용자 이름이 있으면 다른 이름을 고른다

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_lookalike_counts_and_unique_keys(essays, tok):
    doc, distractors = build_lookalike_document(essays, make_needle(Scenario.S2, 0, 0), 4096, 0.5, 0, tok)
    assert len(distractors) >= 4096 // 256 - 1
    keys = re.findall(r"server-(\d{4})", doc); assert len(keys) == len(set(keys))
    assert make_needle(Scenario.S2, 0, 0).value not in distractors

def test_log_needle_uses_documentation_ip():
    ip = make_log_needle(0, 0).value
    assert any(ip.startswith(p) for p in ("192.0.2.", "198.51.100.", "203.0.113."))

def test_log_document_contains_target_once(log_lines, tok):
    n = make_log_needle(1, 2)
    doc = build_log_document(log_lines, n.sentence, 2048, 0.25, 0, tok)
    assert doc.count(n.sentence) == 1
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: lookalike and log documents`

---

### Task 5: 채점기

**Files:**
- Create: `memcliff/scoring.py`
- Test: `tests/test_scoring.py`

**Interfaces:**
- Consumes: `Scenario` (Task 1)
- Produces:
  - `Score(correct: bool, failure: Literal["correct","partial","wrong_value","refusal"], extracted: str | None, char_match: float | None, matched_distractor: bool)`
  - `score(scenario: Scenario, answer: str, output: str, distractors: tuple[str, ...] = ()) -> Score`
- 규칙 (실험 전 고정, `docs/preregistration.md`에도 적음):
  - 공통 정규화: 소문자, 앞뒤 공백·따옴표·마침표 제거, 연속 공백 하나로
  - S1: 정규화한 출력이 정규화한 정답 구절을 **포함**하면 정답
  - S2·S4: 출력에서 첫 7자리 숫자열을 뽑아 **정확히 일치**하면 정답. S4는 뽑은 값이 방해 값이면 `matched_distractor=True`
  - S3: 첫 32자 16진 문자열(대소문자 무시)을 뽑아 정확히 일치하면 정답. 32자가 없으면 가장 긴 16진 문자열(8자 이상)을 뽑음. `char_match` = 같은 자리 글자 일치 수 ÷ 32
  - S3c: 정규화한 출력이 정규화한 구절을 포함하면 정답. `char_match` 대신 단어 단위 일치율
  - S6: 첫 IPv4 주소 정확 일치
  - 실패 모양: 정답이 아니고 뽑은 값이 있으면 → `char_match ≥ 0.5`면 `partial`, 아니면 `wrong_value` / 뽑은 값이 없으면 → `refusal`

- [ ] **Step 1: 실패하는 테스트 작성**
```python
H = "3f9a0c1d2e4b5a6978c0d1e2f3a4b5c6"
def test_hash_extracted_from_sentence_and_uppercase():
    assert score(Scenario.S3, H, f'The checksum is "{H.upper()}".\n').correct

def test_hash_one_char_wrong_is_partial():
    s = score(Scenario.S3, H, H[:-1] + "0")
    assert not s.correct and s.failure == "partial" and s.char_match == 31/32

def test_number_wrong_and_refusal():
    assert score(Scenario.S2, "4817305", "4817350").failure == "partial"
    assert score(Scenario.S2, "4817305", "The document does not mention it.").failure == "refusal"

def test_sentence_containment():
    assert score(Scenario.S1, "smoked paprika", "It is Smoked Paprika.").correct

def test_lookalike_distractor_flag():
    s = score(Scenario.S4, "4817305", "1234567", distractors=("1234567",))
    assert not s.correct and s.matched_distractor
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: scoring rules`

---

### Task 6: llama-server 실행과 로그 점검

**Files:**
- Create: `memcliff/server.py`, `tests/fixtures/server_log_llama_cpu.txt`(집 CPU 실행에서 그대로 복사), `tests/fixtures/server_log_iswa.txt`(KV 캐시가 두 개인 형식, Gemma 서버 첫 실행 후 실제 로그로 교체)
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `ModelSpec`, `KVSpec`, `CTX_SIZE` (Task 1)
- Produces:
  - `ServerFeatures(cache_ram_flag: bool, context_shift_flag: str | None)` — `probe_features(binary: Path) -> ServerFeatures`가 `--help` 출력에서 찾음
  - `server_command(binary: Path, model_path: Path, kv: KVSpec, ctx: int, port: int, feats: ServerFeatures) -> list[str]` — `-m, -c, -ctk, -ctv, -fa on, --parallel 1, -ngl 999, --port`, 지원하면 `--cache-ram 0`과 문맥 밀기 끄기 옵션
  - `LogInfo(k_type: str, v_type: str, kv_mib: float, compute_mib: float, n_kv_caches: int, fallback_warning: bool)`
  - `parse_server_log(text: str) -> LogInfo` — KV 캐시 줄이 여러 개면(일부 층만 긴 범위를 보는 Gemma) 크기를 합침
  - `check_kv(info: LogInfo, kv: KVSpec) -> None` — 형식이 다르거나 `fallback_warning`이면 `KVMismatch` 예외
  - `class LlamaServer` 컨텍스트 매니저: `__init__(cmd: list[str], log_path: Path, port: int)`, `start(timeout_s: float = 600) -> LogInfo`(`/health`가 준비될 때까지 기다림), `stop()`. 준비 전에 프로세스가 끝나면 로그에 메모리 부족 흔적(`out of memory`, `failed to allocate` 등)이 있으면 `ServerOOM`, 아니면 `ServerStartError`

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_command_has_required_flags(tmp_path):
    cmd = server_command(Path("llama-server"), Path("m.gguf"), KVSpec("q4_0","f16"), 131072, 8080,
                         ServerFeatures(cache_ram_flag=True, context_shift_flag="--no-context-shift"))
    s = " ".join(cmd)
    for f in ["-c 131072", "-ctk q4_0", "-ctv f16", "-fa on", "--parallel 1", "--cache-ram 0", "--no-context-shift"]:
        assert f in s

def test_parse_real_cpu_log():
    info = parse_server_log(FIXTURES.joinpath("server_log_llama_cpu.txt").read_text())
    assert info.k_type == "f16" and info.v_type == "f16" and info.kv_mib > 0 and not info.fallback_warning

def test_parse_two_kv_caches_sums():
    info = parse_server_log(FIXTURES.joinpath("server_log_iswa.txt").read_text())
    assert info.n_kv_caches == 2 and info.kv_mib == pytest.approx(EXPECTED_ISWA_SUM)

def test_kv_type_mismatch_aborts():
    with pytest.raises(KVMismatch):
        check_kv(LogInfo("f16","f16",1,1,1,False), KVSpec("q4_0","f16"))

def test_fallback_warning_aborts():
    with pytest.raises(KVMismatch):
        check_kv(LogInfo("q4_0","f16",1,1,1,True), KVSpec("q4_0","f16"))

def test_start_failure_recorded_as_oom(tmp_path):
    fake = tmp_path / "fake_server.sh"
    fake.write_text('#!/bin/sh\necho "cudaMalloc failed: out of memory" >&2\nexit 1\n'); fake.chmod(0o755)
    with pytest.raises(ServerOOM):
        LlamaServer([str(fake)], tmp_path / "log.txt", 9999).start(timeout_s=5)

def test_start_failure_without_oom_is_generic(tmp_path):
    fake = tmp_path / "fake_server.sh"
    fake.write_text('#!/bin/sh\necho "model file not found" >&2\nexit 1\n'); fake.chmod(0o755)
    with pytest.raises(ServerStartError):
        LlamaServer([str(fake)], tmp_path / "log.txt", 9999).start(timeout_s=5)
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현. 대체 경고 감지는 처음에 대소문자 무시 `fall.?back`이 포함된 줄로 하고, **서버 dry-run(Task 9)에서 빌드에 넣지 않은 조합(`q5_1-q5_1`)을 일부러 돌려 실제 경고 문구를 확인한 뒤 그 줄을 고정물로 추가하고 정규식을 좁힌다**
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: llama-server control and log checks`

---

### Task 7: 실행기 (요청, 응답 검증, 재개)

**Files:**
- Create: `memcliff/runner.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `Task`, `read_tasks` (Task 3), `trial_key` (Task 1), `N_PREDICT`, `N_PROBS`, `SEED`
- Produces:
  - `build_payload(task: Task) -> dict` — `{"prompt", "n_predict": 64, "temperature": 0.0, "top_k": 1, "seed": SEED, "n_probs": 2, "cache_prompt": False, "stream": False}`
  - `validate_response(resp: dict, task: Task) -> None` — `resp["truncated"]`가 참이거나 `abs(resp["tokens_evaluated"] - task.prompt_tokens) > 2`면 `InvalidResponse`
  - `AnswerRecord` (jsonl 한 줄): `trial`, `combo`, `kv`, `model_id`, `scenario`, `length`, `depth_idx`, `rep`, `output`, `tokens_evaluated`, `truncated`, `prompt_per_second`, `predicted_per_second`, `top2` (토큰마다 1등·2등 (토큰, 확률)), `valid: bool`, `error: str | None`, `ts`
  - `completed_keys(path: Path) -> set[str]` — 읽을 수 없는 마지막 줄은 무시
  - `run_condition(base_url: str, tasks: list[Task], combo_id: str, kv: KVSpec, out_path: Path, post=requests.post) -> RunSummary(done: int, skipped: int, invalid: int)` — 이미 끝난 시도는 건너뜀, 한 줄씩 쓰고 바로 flush
- 응답 필드 이름(`truncated`, `tokens_evaluated`, `timings`, `completion_probabilities`)은 설치한 llama.cpp 버전에서 Task 9 dry-run으로 확인하고 다르면 여기서 맞춘다

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_payload_disables_cache_and_randomness():
    p = build_payload(TASK)
    assert p["cache_prompt"] is False and p["temperature"] == 0.0 and p["top_k"] == 1 and p["n_probs"] == 2

def test_truncated_response_is_rejected():
    with pytest.raises(InvalidResponse):
        validate_response({"truncated": True, "tokens_evaluated": TASK.prompt_tokens}, TASK)

def test_token_count_mismatch_is_rejected():
    with pytest.raises(InvalidResponse):
        validate_response({"truncated": False, "tokens_evaluated": TASK.prompt_tokens - 500}, TASK)

def test_resume_ignores_partial_last_line(tmp_path):
    out = tmp_path / "a.jsonl"
    out.write_text(json.dumps({"trial": "k1", "valid": True}) + "\n" + '{"trial": "k2", "va')
    assert completed_keys(out) == {"k1"}

def test_run_condition_skips_done_and_records_invalid(tmp_path):
    # 가짜 post: 첫 과제는 정상, 둘째는 truncated=True
    s = run_condition("http://x", [T1, T2], "C1", KVSpec("f16","f16"), tmp_path/"a.jsonl", post=fake_post)
    assert (s.done, s.invalid) == (2, 1)
    s2 = run_condition("http://x", [T1, T2], "C1", KVSpec("f16","f16"), tmp_path/"a.jsonl", post=fake_post)
    assert s2.skipped == 2
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현 (무효 응답도 `valid=False`로 기록해 다시 돌리지 않되 분석에서는 뺀다)
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: runner with validation and resume`

---

### Task 8: GPU 사용량 기록과 메모리 곡선

**Files:**
- Create: `memcliff/memory.py`, `tests/fixtures/nvidia_smi_gpu.csv`, `tests/fixtures/nvidia_smi_apps.csv`
- Test: `tests/test_memory.py`

**Interfaces:**
- Consumes: `LlamaServer`, `server_command`, `parse_server_log` (Task 6), `MEMORY_CURVE_CTXS`
- Produces:
  - `GpuSample(ts: str, used_mib: int, total_mib: int, util_pct: int)`, `parse_gpu_csv(text: str) -> list[GpuSample]` (`nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits`)
  - `other_gpu_processes(own_pids: set[int]) -> list[tuple[int, str, int]]` (`--query-compute-apps=pid,process_name,used_memory`)
  - `class GpuSampler` 컨텍스트 매니저: `__init__(out_csv: Path, interval_ms: int = 1000)` — `nvidia-smi ... -lms 1000`을 하위 프로세스로 돌려 파일에 씀
  - `MemPoint(combo_id: str, kv: str, ctx: int, idle_mib: int, loaded_mib: int, kv_mib: float, compute_mib: float, status: str)`
  - `measure_memory_curve(binary, combo, model_path, kvs, ctxs, out_path) -> list[MemPoint]` — 조건마다 서버를 켜기 전 사용량(`idle_mib`), 켠 뒤 사용량(`loaded_mib`), 로그의 버퍼 크기 기록. 메모리 부족이면 `status="oom"`

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_parse_gpu_csv():
    s = parse_gpu_csv(FIXTURES.joinpath("nvidia_smi_gpu.csv").read_text())
    assert s[0].used_mib > 0 and s[0].total_mib >= s[0].used_mib

def test_other_processes_excludes_own(monkeypatch):
    monkeypatch.setattr(memory, "_run_smi_apps", lambda: FIXTURES.joinpath("nvidia_smi_apps.csv").read_text())
    procs = other_gpu_processes(own_pids={1234})
    assert all(pid != 1234 for pid, _, _ in procs)

def test_memory_curve_marks_oom(monkeypatch, tmp_path):
    class FakeServer:
        def __init__(self, cmd, log_path, port): self.ctx = int(cmd[cmd.index("-c") + 1])
        def start(self, timeout_s=600):
            if self.ctx == 131072: raise ServerOOM("out of memory")
            return LogInfo("f16", "f16", self.ctx / 8, 300.0, 1, False)
        def stop(self): pass
    monkeypatch.setattr(memory, "LlamaServer", FakeServer)
    monkeypatch.setattr(memory, "_used_mib", lambda: 1000)
    pts = measure_memory_curve(Path("bin"), "C1", Path("m.gguf"), (KVSpec("f16", "f16"),), (65536, 131072), tmp_path / "mem.jsonl")
    assert [(p.ctx, p.status) for p in pts] == [(65536, "ok"), (131072, "oom")]
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현 (고정물은 연구실 서버에서 받은 실제 출력이 생기면 교체)
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: gpu sampling and memory curve`

---

### Task 9: 명령줄, 서버 실행 순서서, 사전 등록, 집에서 전체 흐름 확인

**Files:**
- Create: `memcliff/cli.py`, `memcliff/__main__.py`, `scripts/fetch_data.sh`, `scripts/build_llamacpp.sh`, `docs/runbook.md`, `docs/preregistration.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1~8 전부
- Produces: `python -m memcliff <명령>`
  - `check --binary PATH --models DIR [--allow-shared]` → `results/<run_id>/env.json` (GPU 이름·메모리·드라이버, `llama-server --version`, 빌드 옵션의 `GGML_CUDA_FA_QUANTS` 값, 모델 파일 sha256, Python 패키지 버전, 이 저장소 커밋, 디스크 여유). 다른 GPU 프로세스가 있으면 실패
  - `gen-tasks --model-id ID --binary PATH --models DIR [--lengths 2048,8192] [--reps 1]` → 그 모델로 서버를 켜서(`/tokenize`, `/apply-template`만 사용) `tasks/<model_id>/<scenario>.jsonl`과 `manifest.json`(파일별 sha256) 생성. `--lengths`·`--reps`는 집 확인용으로 줄일 때만
  - `copy-check` → 설계 6-5 "베끼기 능력 확인": C1 모델, `f16-f16`, 길이 2048, S1·S2·S3·S3c의 위치 5 × 반복 5 = 100회. 종류마다 25회 중 24회 이상 정답이면 통과. **S3가 통과하지 못하면 본 실험 전에 멈추고 해시 길이를 다시 정한다**
  - `dry-run` → C1 모델, 6개 KV 조건, S1~S3, 길이 2048·8192, 위치 0.5, 반복 0 (36회) + `--capture-fallback`이면 `q5_1-q5_1` 한 번
  - `run --phase N` → 그 단계의 조건을 순서대로: 다른 GPU 프로세스 확인 → `ctx_ladder()` 순서로 서버 시작 시도(메모리 부족이면 다음 단계로 줄임) → `check_kv` → GpuSampler → 그 서버 최대 길이에 들어가는 길이의 과제만 `run_condition` → 서버 종료 → `status.jsonl`에 `{"combo", "kv", "status": "ok"|"oom"|"kv_mismatch"|"error", "ctx_used", "oom_lengths": [...]}` 기록. 줄인 서버 최대 길이로 잰 조건은 분석에서 표시 *(서버 최대 길이 고정에서 벗어나는 경우라 기록해 둠)*
  - `rerun-subset` → 설계 6-5의 재현성 240회를 `results/<run_id>/rerun/`에
  - `memory-curve --combo C1|C2|C3`
  - `bundle` → `results/<run_id>` 전체를 `memcliff_<run_id>.tar.gz`로
  - **사전 등록 확인**: `run`은 `docs/preregistration.md`가 git에 커밋돼 있지 않으면 실행하지 않는다
- `scripts/build_llamacpp.sh`: 고정 커밋으로 `cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"` 빌드. `--cpu`면 CUDA 없이
- `docs/preregistration.md`: 설계 문서의 5절(가설·정의), 6-7(변수), 6-8(분석 계획), Task 5의 채점 규칙을 옮기고 날짜를 적는다
- `docs/runbook.md`: 서버에서 사람이 따라 할 순서 — 저장소 받기 → 데이터·모델 받기 → llama.cpp 빌드 → `check` → `gen-tasks`(모델 3개) → `dry-run --capture-fallback` → `copy-check` → 결과를 집으로 보내 확인 → `run --phase 1`… → `memory-curve` → `rerun-subset` → `bundle` → 집으로 복사

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_run_refuses_without_committed_preregistration(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: False)
    assert main(["run", "--phase", "1"]) != 0
    assert "preregistration" in capsys.readouterr().err

def test_check_fails_on_shared_gpu(monkeypatch):
    monkeypatch.setattr(memory, "other_gpu_processes", lambda own_pids: [(42, "python", 3000)])
    assert main(["check", "--binary", "x", "--models", "y"]) != 0

def test_phase_iterates_conditions_in_order(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_preregistration_committed", lambda: True)
    monkeypatch.setattr(cli, "_run_one_condition", lambda combo, kv, *a, **k: seen.append(kv.label) or "ok")
    main(["run", "--phase", "2"])
    assert seen == ["q4_0-f16", "f16-q4_0", "q8_0-q4_0"]

def test_oom_falls_back_to_smaller_ctx(monkeypatch, tmp_path):
    tried = []
    def fake_start(ctx):
        tried.append(ctx)
        if ctx > 100352: raise ServerOOM("out of memory")
    monkeypatch.setattr(cli, "_start_server_for", fake_start)
    status = cli._start_with_ladder()
    assert tried == [131072, 100352] and status["ctx_used"] == 100352 and status["oom_lengths"] == [129024]
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현 (`argparse`, `main(argv: list[str]) -> int`, 오류 메시지는 stderr)
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5: 집에서 전체 흐름 확인 (WSL)**
  - `scripts/build_llamacpp.sh --cpu`, 아주 작은 GGUF 모델 하나(약 0.5B, 1 GB 미만)를 WSL 안에 받음. **8B·12B 모델은 집에 받지 않는다 (C: 여유 25 GB)**
  - `gen-tasks --lengths 2048,8192 --reps 1` → `dry-run --kvs f16-f16,q8_0-q8_0,q4_0-q4_0` (집 CPU에서는 기본 3조건만) → 결과 jsonl 확인
  - 이때 나온 서버 로그를 `tests/fixtures/server_log_llama_cpu.txt`로 저장하고 Task 6 테스트를 다시 돌림
  - Expected: 18회(3조건 × S1~S3 × 길이 2) 모두 `valid=true`, `status.jsonl`이 모두 `ok`. 아주 작은 모델이라 정답률은 상관없음
- [ ] **Step 6:** `docs/preregistration.md` 커밋 (첫 서버 실행 전), 커밋 `feat: cli, runbook and preregistration`

---

### Task 10: 분석기

**Files:**
- Create: `memcliff/analysis.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Consumes: `AnswerRecord` 파일들 (Task 7), `score` (Task 5), `MemPoint` (Task 8), `status.jsonl`
- Produces:
  - `load_results(run_dirs: list[Path], tasks_dir: Path) -> pd.DataFrame` — 각 줄을 채점해 `correct`, `failure`, `char_match` 열 추가, `valid=False` 제외
  - `wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]`
  - `success_table(df) -> pd.DataFrame` — (combo, kv, scenario, length)마다 `k, n, rate, ci_low, ci_high` (위치 5 × 반복 5 = 25 합산), 위치별 표는 `success_by_depth(df)`
  - `reliable_length(rates: Mapping[int, float], threshold: float = 0.9) -> int | None` — 가장 짧은 길이부터 연속으로 기준 이상인 마지막 길이
  - `find_cliff(rates: Mapping[int, float], drop: float = 0.5) -> tuple[int, int] | None` — 첫 50%p 이상 하락 구간
  - `mcnemar_exact(b: int, c: int) -> float` (양측, `scipy.stats.binomtest`)
  - `paired_compare(df, cond_a: dict, cond_b: dict, lengths: tuple[int, ...] | None = None) -> PairedResult(b: int, c: int, p: float, diff: float, diff_ci: tuple[float, float])` — 같은 (시나리오, 길이, 위치, 반복)끼리 짝지음
  - `onset_length(df, cond: dict, baseline: dict, alpha: float = 0.05) -> int | None`
  - `confirmatory_tests(df) -> pd.DataFrame` — C1의 H2·H3·H4 검정 3개와 Holm 보정 p값 (2026-11-13 결정)
  - `fit_length(points: list[MemPoint], gpu_gib: float, reserve_gib: float) -> int` — `status="ok"` 점들로 `loaded_mib`를 길이에 대해 직선으로 맞추고 (gpu_gib − reserve_gib)×1024 MiB에 닿는 길이를 1024 단위로 내림, 0 ~ 131072로 자름
  - `h6_ratio(points: list[MemPoint], kv_label: str, ctx: int) -> float` — (압축 없음 대비 전체 절감 MiB) ÷ (KV 캐시 이론 절감 MiB). 이론 비율은 q8_0 = 8.5/16, q4_0 = 4.5/16, 섞은 조합은 K·V 각각 반씩
  - `reproducibility(original: pd.DataFrame, rerun: pd.DataFrame) -> float` — 같은 시도의 출력이 글자까지 같은 비율
  - `oom_cells(status_files) -> set[tuple[str, str, int]]` — (조합, KV, 문서 길이) 단위의 "메모리 부족" 칸. `status.jsonl`의 `oom_lengths`에서 만든다

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_wilson_25_of_25():
    lo, hi = wilson(25, 25); assert lo == pytest.approx(0.8668, abs=1e-4) and hi == 1.0

def test_reliable_length_requires_all_shorter():
    r = {2048: 1.0, 4096: 0.84, 8192: 0.96, 16384: 0.4}
    assert reliable_length(r) == 2048 and reliable_length(r, threshold=0.8) == 8192

def test_find_cliff():
    assert find_cliff({2048: 1.0, 4096: 0.92, 8192: 0.36, 16384: 0.0}) == (4096, 8192)
    assert find_cliff({2048: 1.0, 4096: 0.8, 8192: 0.6, 16384: 0.4}) is None

def test_mcnemar_exact():
    assert mcnemar_exact(8, 0) == pytest.approx(0.0078125)

def test_fit_length_linear():
    # 이 실행이 쓴 양(loaded − idle): 32K에서 10 GiB, 64K에서 14 GiB → 32K당 4 GiB
    pts = [MemPoint("C1","f16-f16",32768,500,10*1024+500,0,0,"ok"),
           MemPoint("C1","f16-f16",65536,500,14*1024+500,0,0,"ok")]
    assert fit_length(pts, gpu_gib=12, reserve_gib=1.0) == 40960   # 11 GiB까지 → 32768 + 32768/4

def test_oom_cells_marked(tmp_path):
    line = {"combo":"C2","kv":"f16-f16","status":"ok","ctx_used":100352,"oom_lengths":[129024]}
    (tmp_path/"status.jsonl").write_text(json.dumps(line) + "\n")
    assert ("C2", "f16-f16", 129024) in oom_cells([tmp_path/"status.jsonl"])
```
  - `fit_length`는 `loaded_mib − idle_mib`(이 실행이 쓴 양)로 직선을 맞추고, 작은 GPU 환산 때는 거기에 여유만 더한다 *(제 판단: 연구실 GPU의 바탕 사용량이 작은 GPU와 다를 수 있음)*
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현
- [ ] **Step 4:** 실행 → PASS
- [ ] **Step 5:** 커밋 `feat: analysis and preregistered tests`

---

### Task 11: 발표용 그림과 시연 페이지

**Files:**
- Create: `memcliff/figures.py`, `demo/index.html`, `demo/app.js`, `demo/style.css`, `demo/vendor/plotly.min.js`(고정 버전 사본), `demo/data/demo.json`(생성물)
- Test: `tests/test_figures.py`

**Interfaces:**
- Consumes: Task 10의 함수와 표
- Produces:
  - `export_demo_data(df, mem_points, oom, out: Path) -> dict` — 키: `heatmaps`(조합·KV·시나리오별 길이 × 위치 성공률), `curves`(길이별 성공률과 신뢰구간), `reliable`(믿을 수 있는 길이 표, 80/90/95%), `fit`(GPU 8·12·24 GB × 여유 0.5/1.0/1.5 × KV별 들어가는 길이), `examples`(틀린 글자 비교 예시, 로그 예시), `meta`(각 숫자의 출처 종류 `measured`/`computed`, 측정 GPU, llama.cpp 커밋)
  - `make_figures(df, out_dir: Path) -> list[Path]` — 발표용 PNG: 색칠 지도, 절벽 곡선, 종류별 비교, K·V 비교, GPU 처방 표
- 시연 페이지: 설계 8절 배치. 압축 슬라이더, 숨기는 것 종류 버튼, 모델 선택, "내 GPU 처방전"(GPU 크기·문서 길이 선택 → 들어가나 / 믿을 수 있나 / 권장 설정), 틀린 글자 빨간색 비교, 지현의 로그 예시. 모든 숫자 옆에 `실측` 또는 `계산` 표시. `demo.json`을 fetch 없이 `<script>`로 읽어 파일로 열어도 동작
- 공유 링크용은 같은 페이지를 그대로 올린다 (오프라인 사본 대신 고정 버전 CDN 주소 사용 가능)

- [ ] **Step 1: 실패하는 테스트 작성**
```python
def test_demo_data_schema(sample_df, sample_mem, tmp_path):
    d = export_demo_data(sample_df, sample_mem, set(), tmp_path/"demo.json")
    assert {"heatmaps","curves","reliable","fit","examples","meta"} <= d.keys()
    assert all(v["source"] in ("measured","computed") for v in d["fit"])

def test_oom_cells_appear_as_null(sample_df, sample_mem, tmp_path):
    d = export_demo_data(sample_df, sample_mem, {("C2","f16-f16",129024)}, tmp_path/"demo.json")
    assert d["curves"]["C2"]["f16-f16"]["S1"]["129024"] is None
```
- [ ] **Step 2:** 실행 → FAIL
- [ ] **Step 3:** 구현 (`figures.py`는 matplotlib, 시연은 plotly.js)
- [ ] **Step 4:** 실행 → PASS, 그리고 `demo/index.html`을 브라우저에서 파일로 열어 슬라이더·처방전이 동작하는지 눈으로 확인
- [ ] **Step 5:** 커밋 `feat: figures and offline demo page`

---

## 일정과의 연결
| 설계 일정 | 이 계획의 Task |
| --- | --- |
| 11/13~16 집에서 코드 작성, CPU로 흐름 확인 | Task 1~9 |
| 11/17~19 서버 빌드·점검·기준선 | Task 9의 runbook으로 사람이 실행 (`check` → `gen-tasks` → `dry-run --capture-fallback` → `copy-check` → `run --phase 1`의 압축 없음부터) |
| 11/20~27 본 실험 | `run --phase 1~6`, `memory-curve`, `rerun-subset` (밤마다). 그동안 집에서 Task 10·11 |
| 11/28~12/6 분석·시연·발표 | Task 10·11 결과로 |

## 아직 열려 있는 것 (계획 실행 전에 확인)
- 연구실 GPU 모델·메모리, 밤 시간대 약 1주 단독 사용 가능 여부
- 서버의 CUDA 빌드 도구, Python ≥ 3.10, 인터넷, 디스크 여유(모델 약 25 GB + 과제·결과)
- S6에 쓸 공개 로그 데이터셋과 사용 조건
- 에세이 원본 위치(기존 찾기 연구 저장소의 Paul Graham 에세이 폴더)와 저장소 커밋 고정

---

# 추가 계획 (2026-11-16): GPU 서버(V100 16 GB × 4, POWER) 대응

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 받은 GPU 서버(IBM POWER ppc64le, AlmaLinux 8.10, Tesla V100 16 GB × 4, CUDA 12.4, sudo·git·python3 없음)에서, 모든 조건을 GPU 2장 한 쌍으로 실행하고 두 쌍을 동시에 돌릴 수 있게 한다. 첫 실험 전에 남은 작은 수정 2개도 함께 끝낸다.

**Architecture:** 기존 `memcliff`에 GPU 선택(`--gpus`)을 더한다. 서버는 선택한 GPU만 보이게(`CUDA_VISIBLE_DEVICES`) 띄우고 층 단위로 반씩 나눈다. GPU 확인·메모리 기록은 선택한 GPU 번호만 대상으로 한다. 서버 환경은 conda로 저장소 안 `.venv`에 만들어, 실행 순서서의 `.venv/bin/python` 명령을 그대로 쓴다.

**Tech Stack:** 기존과 같음 + conda-forge(ppc64le), CUDA 12.4 nvcc, conda의 gcc 12

**Spec:** `docs/design.md` 12-A절·12-B절 (승인 2026-11-16), `docs/preregistration.md`

## Global Constraints (추가분)
- 모든 실험 조건(dry-run, copy-check, run, rerun-subset, placement-check)은 **GPU 2장 한 쌍**: 서버 환경 `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<선택한 GPU들>`, 명령에 `-sm layer -ts 1,1`(GPU 수만큼 1)과 `--main-gpu 0`
- (12-B) `--gpus`의 번호는 nvidia-smi가 보여 주는 번호. 서버에는 **UUID로** 넘긴다 (`CUDA_VISIBLE_DEVICES=GPU-…,GPU-…`, Task 15). 메모리 기록·`-i` 선택은 nvidia-smi 번호 그대로
- (12-B) 서버의 모든 명령은 `conda activate "$PWD/.venv"` 뒤에 실행한다 (빌드와 사전 등록 확인이 `git`을 이름으로 부름)
- (12-B) 확증 검정은 **3개(H2, H3, H4)**, 칸(위치 × 반복) 25개 단위의 부호 뒤집기 정확 검정, 같은 `ctx`끼리만 짝짓기 (Task 17). 문서에 "확증 4개"가 남아 있으면 안 된다
- 두 쌍: A = GPU `0,1` · 포트 `8090`, B = GPU `2,3` · 포트 `8091`. A는 단계 1 → 3 → 5, B는 단계 2 → 4 → 6
- **메모리 곡선은 GPU 한 장**(`--gpu`, 기본 0)
- GPU가 2장 이상 보이는데 `--gpus`(메모리 곡선은 `--gpu`)를 주지 않으면 실행하지 않는다
- 서버 설치는 sudo 없이 conda-forge로, 저장소 안 `.venv`에 (`python=3.11`, `git`, `cmake>=3.24`, `make`, `gxx=12`, numpy·pandas·scipy·matplotlib·requests·pytest·requests-mock)
- llama.cpp 빌드: CUDA 12.4 (`/usr/local/cuda-12.4`), 호스트 컴파일러는 `.venv`의 gcc 12. `CMAKE_CUDA_ARCHITECTURES`: `CUDA_ARCHITECTURES`가 있으면 그 값, 없으면 `nvidia-smi --query-gpu=compute_cap`로 자동(V100 = `70`). **nvidia-smi가 있는데 값을 못 읽으면 오류로 멈춘다**; `86`은 nvidia-smi가 없을 때(집 WSL 확인용)만. 실행 순서서는 `CUDA_ARCHITECTURES=70`을 명시 (12-B)
- **커밋 메시지에 Claude 공동 작성자 줄(`Co-Authored-By: Claude ...`)을 넣지 않는다** (사용자 지시, 2026-11-13). 위 원래 계획의 해당 줄은 이것으로 대체된다
- 기존 Global Constraints(엔진, 모델, KV 조건, 길이, 위치, 반복, 생성 설정, 판정, 서버 AI 에이전트 금지)는 그대로

## Review Focus (추가분)
1. **같은 run-id에서 두 명령이 동시에**(다른 단계, 다른 GPU 쌍) 돌 때 서로의 파일을 덮어쓰지 않는다 (Task 12 `test_two_pairs_write_separate_job_folders`)
2. **단계를 다른 GPU 쌍으로 이어서 실행**(0·1에서 시작, 2·3에서 재개): GPU 수와 모델명이 같으면 허용, 수가 다르면 거부 (Task 12 `test_resume_on_other_pair_allowed_same_model`, `test_resume_with_different_gpu_count_refused`)
3. **다른 GPU의 다른 사용자 프로세스**가 우리 쌍을 "함께 사용"으로 표시하지 않는다 (Task 12 `test_other_processes_filtered_by_selected_gpus`)
4. **빌드가 시스템 gcc 8.5를 집어 들어** nvcc와 맞지 않는 일 (Task 13 `test_print_config_uses_env_compiler_and_detected_arch`)
5. **`--gpus` 없이 4장 서버에서 실행**하면 4장에 몰래 퍼지지 않고 분명한 오류 (Task 12 `test_multi_gpu_without_gpus_option_refused`)
6. **한 카드만 거의 꽉 찬 배치**(`-ts 1,1`이어도 카드별 메모리가 반반이 아님): 긴 요청 점검이 그 카드를 이름으로 짚고 실패로 끝난다 (Task 15 `test_placement_report_flags_low_headroom`)
7. **서버는 뜨지만 긴 문서 처리 중 메모리 부족**: 메모리 곡선 점이 `long_status = "oom"`이 되고 들어가는 길이 계산에 쓰이지 않는다 (Task 16 `test_long_request_oom_marks_point`, `test_fit_uses_peak_and_skips_long_oom`)
8. **두 시도의 서버 최대 길이(`ctx`)가 다른 쌍**: 확증·탐색 비교에서 빠지고 수와 길이가 보고된다 (Task 17 `test_pairs_with_different_ctx_dropped_and_counted`)
9. **칸마다 다른 글이지만 길이끼리는 같은 판**: 같은 칸은 모든 길이에서 같은 에세이로 시작한다 (Task 17 `test_same_slot_same_start_across_lengths`)
10. **git이 PATH에 없는 서버 셸**(conda 환경을 안 켬): `check`와 빌드가 "conda activate"를 알려 주며 멈춘다 (Task 13 `test_build_without_git_says_activate`, Task 14 `test_check_without_git_names_conda_activate`)

---

### Task 12: GPU 쌍 선택과 GPU별 확인

**Files:**
- Modify: `memcliff/server.py` (`server_env`, `server_command`, `LlamaServer`), `memcliff/memory.py` (`_used_mib`, `other_gpu_processes`, `GpuSampler`, `GpuSample`, `measure_memory_curve`), `memcliff/cli.py` (옵션, 조건 실행, `check`, job_meta, 상태 줄), `memcliff/analysis.py` (job_meta 비교 표시만)
- Test: `tests/test_server.py`, `tests/test_memory.py`, `tests/test_cli.py`, fixture `tests/fixtures/nvidia_smi_gpus_uuid.csv`, `tests/fixtures/nvidia_smi_apps_uuid.csv` (합성, 첫 줄 `# SYNTHETIC`)

**Interfaces:**
- Produces:
  - `server_env(environ=None, gpus: tuple[int, ...] = ()) -> dict[str, str]` — 기존처럼 `LLAMA_ARG_*` 제거. `gpus`가 있으면 `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=",".join(gpus)`
  - `server_command(..., feats, gpus: tuple[int, ...] = ()) -> list[str]` — `len(gpus) >= 2`면 `-sm layer -ts 1,1[,…] --main-gpu 0` 추가, 그 외는 지금과 같음
  - `LlamaServer(cmd, log_path, port, kill_after_s=5.0, env: dict[str, str] | None = None)` — `env`가 없으면 `server_env()`
  - `_used_mib(indices: Sequence[int] = (0,)) -> int` — `--query-gpu=index,memory.used`에서 고른 번호들의 합
  - `gpu_uuid_map() -> dict[str, int]` (uuid → 물리 번호), `other_gpu_processes(own_pids, indices: Sequence[int] | None = None)` — `--query-compute-apps=gpu_uuid,pid,process_name,used_memory`, `indices`가 있으면 그 GPU 위 프로세스만
  - `GpuSample(..., gpu_index: int | None = None)` (마지막 필드), `GPU_QUERY`에 `index` 열 추가, `parse_gpu_csv`는 옛 4열과 새 5열 모두 읽음, `GpuSampler(out_csv, interval_ms=1000, kill_after_s=5.0, gpus: tuple[int, ...] = ())` — `gpus`가 있으면 `-i 0,1`
  - `measure_memory_curve(..., gpus: tuple[int, ...] = (0,))` — 서버를 그 GPU 한 장으로, 메모리도 그 GPU만
  - CLI: `dry-run`, `copy-check`, `run`, `rerun-subset`, `gen-tasks`, `check`에 `--gpus` (쉼표 목록, 예 `0,1`), `memory-curve`에 `--gpu N` (기본 0). `--gpus` 생략: 보이는 GPU가 1장이면 `(0,)`, 2장 이상이면 오류 ("several GPUs are visible: pass --gpus, e.g. --gpus 0,1"). nvidia-smi가 없는 집 CPU에서는 생략 가능(빈 튜플)
  - job_meta에 `gpus`(번호), `gpu_names`(선택한 GPU 이름 목록) 기록. **재개 비교는 `len(gpus)`와 `gpu_names`만** (번호는 비교하지 않음). 상태 줄에 `gpus` 추가
  - `check --gpus 0,1`: 여러 GPU가 보여도 `--gpus`가 있으면 통과, 선택한 GPU만 다른 프로세스 확인. 기존 "CUDA_VISIBLE_DEVICES를 설정하라" 문제는 `--gpus`가 없을 때만

- [ ] **Step 1: 실패하는 테스트**
```python
def test_server_command_pair_split():
    cmd = server_command(BIN, MODEL, KVSpec("f16","f16"), 131072, 8090, FEATS, gpus=(0, 1))
    s = " ".join(cmd)
    assert "-sm layer" in s and "-ts 1,1" in s and "--main-gpu 0" in s

def test_server_command_single_unchanged():
    assert server_command(BIN, MODEL, KV, 4096, 8090, FEATS) == server_command(BIN, MODEL, KV, 4096, 8090, FEATS, gpus=(0,))

def test_server_env_sets_visible_devices():
    env = server_env({"LLAMA_ARG_UBATCH": "8", "PATH": "/x"}, gpus=(2, 3))
    assert env["CUDA_VISIBLE_DEVICES"] == "2,3" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "LLAMA_ARG_UBATCH" not in env

def test_used_mib_sums_selected(monkeypatch):   # fixture rows: "0, 1000" "1, 2000" "2, 4000" "3, 8000"
    assert memory._used_mib((0, 1)) == 3000 and memory._used_mib((3,)) == 8000

def test_other_processes_filtered_by_selected_gpus(monkeypatch):
    # apps fixture: one foreign process on GPU uuid of index 3
    assert memory.other_gpu_processes(set(), indices=(0, 1)) == []
    assert len(memory.other_gpu_processes(set(), indices=(2, 3))) == 1

def test_sampler_selects_gpus(tmp_path):
    assert "-i" in GpuSampler(tmp_path/"g.csv", gpus=(2, 3)).command()

def test_multi_gpu_without_gpus_option_refused(monkeypatch, capsys):   # 4 GPUs visible
    assert main(["run", "--phase", "1"]) == 2 and "--gpus" in capsys.readouterr().err

def test_two_pairs_write_separate_job_folders(...):   # phase 1 on 0,1 and phase 2 on 2,3 in one run-id
    # each phase folder has its own job_meta.json (gpus recorded) and status.jsonl; env.json untouched by run

def test_resume_on_other_pair_allowed_same_model(...):   # start phase on (0,1), resume on (2,3), same gpu_names -> ok
def test_resume_with_different_gpu_count_refused(...):   # start on (0,1), resume on (0,) -> SetupError naming gpus

def test_memory_curve_uses_one_gpu(...):   # --gpu 1 -> server env CUDA_VISIBLE_DEVICES == "1", _used_mib called with (1,)
```
- [ ] **Step 2:** `pytest tests/test_server.py tests/test_memory.py tests/test_cli.py -q` → 새 테스트 FAIL
- [ ] **Step 3:** 구현 (위 Interfaces 그대로. 기존 인자 기본값은 지금 동작을 그대로 유지)
- [ ] **Step 4:** 같은 명령 → PASS, 전체 `pytest -q -W error` → PASS
- [ ] **Step 5:** 커밋 `feat: run conditions on a selected GPU pair` (Claude 줄 없음)

---

### Task 13: POWER 서버 설치 스크립트와 빌드 설정

**Files:**
- Create: `scripts/setup_server_env.sh`
- Modify: `scripts/build_llamacpp.sh`
- Test: `tests/test_scripts.py`

**Interfaces:**
- Produces:
  - `scripts/setup_server_env.sh [--env-dir DIR] [--update]`: sudo 없이 `conda create -y -p "${ENV_DIR:-<repo>/.venv}" -c conda-forge --override-channels python=3.11 git "cmake>=3.24" make "gxx=12" numpy pandas scipy matplotlib requests pytest requests-mock pip`. 이미 있으면 `--update` 없이는 멈춤. 마지막에 확인: `.venv/bin/python -c "import numpy, pandas, scipy, matplotlib, requests"`, `.venv/bin/git --version`, `.venv/bin/cmake --version`, 환경의 g++ 버전 출력, 그리고 **다음에 칠 줄 `conda activate "<환경 경로>"`를 출력** (12-B). `conda`가 없으면 분명한 메시지
  - `scripts/build_llamacpp.sh`에 `--print-config` (빌드하지 않고 정해진 값만 출력: `CUDA_ARCHITECTURES=`, `CMAKE=`, `CXX=`, `CUDA_HOST_COMPILER=`, `NVCC=`), 그리고:
    - 아키텍처 (12-B): `CUDA_ARCHITECTURES`가 있으면 그대로. 없고 `nvidia-smi`가 PATH에 있으면 `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`의 첫 줄에서 점을 빼서 사용 (`7.0` → `70`). **nvidia-smi가 있는데 실패하거나 빈 값·숫자가 아닌 값이면 종료 코드 1**과 "could not read the GPU compute capability; set CUDA_ARCHITECTURES (V100: 70)". nvidia-smi가 없을 때만 `86` (출력에 "no nvidia-smi: defaulting to 86" 한 줄)
    - 빌드할 때(`--print-config`가 아닐 때) 처음에 `git`이 PATH에 없으면 종료 코드 1과 `conda activate "$PWD/.venv"`를 알려 주는 메시지 (12-B)
    - `.venv/bin`에 conda gcc(`*-conda-linux-gnu-g++` 또는 `g++`)가 있으면 그걸 `CMAKE_CXX_COMPILER`·`CMAKE_CUDA_HOST_COMPILER`로, `*-gcc`를 `CMAKE_C_COMPILER`로. 없으면 지금처럼 시스템 컴파일러
    - cmake는 지금처럼 `.venv/bin/cmake` (conda 환경이면 이미 있음, pip 설치는 없을 때만)
- 둘 다 `set -euo pipefail`, sudo·apt·yum·dnf 없음

- [ ] **Step 1: 실패하는 테스트**
```python
def test_scripts_parse():                      # bash -n on both scripts
def test_no_sudo_or_system_package_managers(): # no "sudo", "apt", "yum", "dnf" words in scripts/*.sh
def test_print_config_uses_env_compiler_and_detected_arch(tmp_path):
    # fake repo layout with .venv/bin/powerpc64le-conda-linux-gnu-g++ (+ -gcc) and a fake nvidia-smi on PATH printing "7.0"
    out = run(["bash", "scripts/build_llamacpp.sh", "--print-config"], env=...)
    assert "CUDA_ARCHITECTURES=70" in out and "conda-linux-gnu-g++" in out
def test_print_config_falls_back_to_86_without_nvidia_smi(tmp_path): ...
def test_print_config_env_arch_wins(tmp_path):            # CUDA_ARCHITECTURES=70, fake nvidia-smi prints "8.6" -> "CUDA_ARCHITECTURES=70"
def test_print_config_fails_when_nvidia_smi_gives_no_cap(tmp_path):
    # fake nvidia-smi on PATH that prints nothing (and one that exits 1): exit != 0, message names CUDA_ARCHITECTURES, no "=86"
def test_build_without_git_says_activate(tmp_path):      # PATH = temp dir with only the tools the script needs before its git check
    # exit != 0 and "conda activate" in the output; nothing built
def test_setup_refuses_existing_env_without_update(tmp_path): # fake conda on PATH; existing dir -> exit != 0, message mentions --update
def test_setup_prints_activate_line(tmp_path):           # fake conda that creates the dir -> output has 'conda activate "<dir>"'
```
- [ ] **Step 2:** `pytest tests/test_scripts.py -q` → FAIL
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS, 전체 `pytest -q -W error` → PASS. 집 WSL(x86_64)에서 `bash scripts/build_llamacpp.sh --print-config` 실행 결과를 보고서에 붙임
- [ ] **Step 5:** 커밋 `feat: conda server setup and build config for the POWER GPU server`

---

### Task 14: 사전 등록·실행 순서서 수정과 남은 작은 수정 2개

**Files:**
- Modify: `memcliff/runner.py` (`completed_keys`), `memcliff/cli.py` (`check`의 git 확인), `docs/preregistration.md`, `docs/runbook.md`
- Test: `tests/test_runner.py`, `tests/test_cli.py`, `tests/test_docs.py` (새로)

**Interfaces / 내용:**
- `completed_keys(path)`: **줄바꿈으로 끝나지 않은 마지막 줄은 내용이 온전한 JSON이어도 끝나지 않은 것으로 본다** (그 시도를 다시 돌림). CLI가 남은 시도를 셀 때와 `run_condition`이 같은 판단을 하게 된다 (최종 검토의 B8 잔여)
- (12-B) `check`: `shutil.which("git")`이 없으면 문제 목록에 `git is not on PATH: activate the conda env first (conda activate "$PWD/.venv")` (사전 등록 커밋 확인이 git을 부르므로). 다른 명령은 그대로
- 이 작업은 Task 15~17 뒤에 한다. 사전 등록의 2·3-5·3-6·4·9절은 Task 16·17이 이미 고쳤으므로 여기서는 7절과 **변경 기록 한 줄**(12-A와 12-B 전체, 날짜 2026-11-16, "서버 실행 전")만 쓰고, 다른 절과 어긋나는 데가 없는지 읽어 본다
- `docs/preregistration.md` (한국어, 기존 문체):
  - 5절 알려진 한계: 정답을 포함한 더 긴 16진 문자열은 `char_match = 1 − 넘친 글자 수/32`이고 0.5 이상이면 `partial`, 아니면 `wrong_value` → **49자 이상이면 `wrong_value`** 로 고침
  - 7절 고정 조건: 서버(v1005, POWER ppc64le, AlmaLinux 8.10, Tesla V100-SXM2 16 GB × 4, 드라이버 550.54.15, CUDA 12.4), 빌드(conda gcc 12 호스트 컴파일러, `CMAKE_CUDA_ARCHITECTURES=70`), **모든 실험 조건은 GPU 2장 한 쌍**(`CUDA_VISIBLE_DEVICES`로 두 장만, `-sm layer -ts 1,1 --main-gpu 0`), 두 쌍 동시 실행과 단계 배정(A: 1→3→5, B: 2→4→6), 메모리 곡선은 GPU 한 장. 32 GB 쌍에서는 모든 조건이 128K에 들어갈 것으로 보지만 서버 최대 길이 줄이기 규칙은 안전장치로 유지
  - 3-5절: 들어가는 길이는 한 장으로 잰 메모리 곡선에서 계산
  - 한계: V100은 2017년 데이터센터 GPU(Volta)라 소비자용 GPU와 계산 커널이 다를 수 있음
  - (12-B) 7절에 GPU는 UUID로 넘기고 기록함, 본 실험 전 두 쌍의 긴 요청 배치 점검(`placement-check`, C2 f16-f16 129,024토큰, 카드별 여유 1,024 MiB 이상)
  - 변경 기록에 한 줄 (위 참고)
- `docs/runbook.md` (한국어): 이 서버 기준으로 다시 쓰기
  - 0단계: `uname -m`(ppc64le), `conda --version`, `nvidia-smi`(4장), `nvcc` 확인
  - 1단계: git이 없으므로 먼저 `conda create -y -p ~/mc-tools -c conda-forge git`, 그다음 `~/mc-tools/bin/git clone https://github.com/thecoldestm0ment/memory-cliff.git` (비밀번호 자리에 **이 저장소만 읽을 수 있는 fine-grained 토큰**, 토큰 만드는 법 3줄), `bash scripts/setup_server_env.sh`, 그리고 **`conda activate "$PWD/.venv"`** — 이후 모든 단계는 이 줄을 친 셸에서 (새 ssh 접속·tmux 창마다 `cd ~/memory-cliff && conda activate "$PWD/.venv"` 다시). 확인: `which git python` 이 `.venv` 안을 가리킴, `python -m pytest -q`
  - 이후 명령은 `python -m memcliff …` (활성화한 환경의 python)
  - 2·3단계: 데이터·모델 받기는 그대로, 빌드는 **`CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh`** (conda 컴파일러). 먼저 `--print-config`로 `CUDA_ARCHITECTURES=70`과 conda g++를 확인
  - 4~8단계: 모든 명령에 `--gpus 0,1` (점검 단계는 한 쌍으로 충분). dry-run C3(Gemma)에서 빠른 주의 연산이 안 되면(오류·kv_mismatch) **멈추고 결과를 집으로**
  - (12-B) 8-1단계: 긴 요청 배치 점검을 **두 쌍 모두**: `python -m memcliff placement-check --combo C2 --kv f16-f16 --length 129024 --gpus 0,1 --port 8090`, 이어서 `--gpus 2,3 --port 8091`. 실패(종료 코드 1)면 멈춤. 성공해도 `results/<run-id>/placement_*/placement.json`과 dry-run 폴더들을 집으로 보내고, **집에서 다시 계산한 일정을 받은 뒤** 9단계 시작
  - 9단계: 두 쌍 동시 실행 — tmux 창 두 개(또는 nohup)로 A `--gpus 0,1 --port 8090`: `run --phase 1`, 끝나면 3, 5 / B `--gpus 2,3 --port 8091`: 2, 4, 6. 각자 로그 파일 분리. 멈추는 법(`kill -INT`)
  - 10단계: 메모리 곡선 `memory-curve --combo C1 --gpu 0` (C2, C3 차례로), 두 쌍 실행이 끝난 뒤. 점마다 긴 요청을 하나씩 처리하므로 조합당 30~60분 (12-B)
  - 11·12단계: `rerun-subset --gpus 0,1`, `bundle`, 집에서 가져오기: Windows PowerShell에서 `scp cpsgpu:~/memory-cliff/memcliff_run1.tar.gz .`
  - VS Code Remote-SSH는 이 서버(POWER)에서 동작하지 않으므로 터미널 ssh만 쓴다는 한 줄
- `tests/test_docs.py`: 실행 순서서에 `conda activate "$PWD/.venv"`, `CUDA_ARCHITECTURES=70`, `placement-check`, `--gpus 0,1`, `--gpus 2,3`, `--port 8091`, `setup_server_env.sh`, `memory-curve --combo C1 --gpu 0`이 있고, `sudo`가 없음. 사전 등록에 `-sm layer`, `V100`, `49`, `UUID`, `부호 뒤집기`, `외삽`이 있음. `docs/*.md` 어디에도 확증 검정 수를 4로 적은 문구가 없음 (금지 문구 목록은 `tests/test_docs.py`에: "확증 가설 4"·"검정 4" 뒤에 "개")

- [ ] **Step 1: 실패하는 테스트**
```python
def test_newline_less_last_line_is_not_completed(tmp_path):
    p = tmp_path/"a.jsonl"
    p.write_text(json.dumps({"trial": "A", "failure": None}) + "\n" + json.dumps({"trial": "B", "failure": None}))
    assert completed_keys(p) == {"A"}

def test_cli_pending_matches_runner_after_cut_line(...):   # CLI-level: the cut trial is re-run, not skipped
def test_check_without_git_names_conda_activate(monkeypatch, capsys):  # shutil.which("git") -> None: problem line has "conda activate"
```
  + `tests/test_docs.py`의 문자열 확인
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현과 문서 수정
- [ ] **Step 4:** PASS, 전체 `pytest -q -W error` → PASS
- [ ] **Step 5:** 커밋 `fix: newline-less last line is unfinished; docs for the V100 pair server` (Claude 줄 없음)

---

### Task 15: GPU UUID와 긴 요청 배치 점검 (12-B)

**Files:**
- Modify: `memcliff/memory.py` (`gpu_uuids`, `gpu_peaks`), `memcliff/server.py` (`server_env`), `memcliff/cli.py` (UUID 해석, job_meta, `placement-check`), `memcliff/analysis.py` (배치 점검 폴더 무시만)
- Test: `tests/test_memory.py`, `tests/test_server.py`, `tests/test_cli.py`, `tests/test_analysis.py`

**Interfaces:**
- Consumes (Task 12): `gpu_names`, `_gpu_column`, `GpuSample.gpu_index`, `GpuSampler(..., gpus=)`, CLI `--gpus` 해석, job_meta `gpus`/`gpu_names`
- Produces:
  - `memory.gpu_uuids(indices: Sequence[int]) -> list[str]` — 고른 GPU의 UUID를 그 순서로 (`_gpu_column("uuid")`). 번호가 없거나 nvidia-smi가 없으면 `[]`, 모르는 번호는 `ValueError`
  - `server_env(environ=None, gpus: tuple[int, ...] = (), uuids: Sequence[str] = ()) -> dict[str, str]` — `uuids`가 있으면 `CUDA_VISIBLE_DEVICES = ",".join(uuids)` (길이가 `gpus`와 다르면 `ValueError`), 없으면 Task 12처럼 번호. `CUDA_DEVICE_ORDER=PCI_BUS_ID`는 그대로
  - CLI: `--gpus`를 해석한 뒤 nvidia-smi가 있으면 `gpu_uuids(gpus)`로 UUID를 얻어 서버 환경에 넘긴다 (모든 조건 실행과 `memory-curve --gpu`). job_meta에 `gpu_uuids` 기록 (**재개 비교에는 넣지 않음**: 다른 쌍에서 이어 하기 허용은 그대로)
  - `memory.gpu_peaks(samples: Sequence[GpuSample]) -> dict[int, tuple[int, int, int]]` — GPU 번호 → (첫 used, 최대 used, total). `gpu_index`가 없는 행은 무시
  - CLI `placement-check [--combo C2] [--kv f16-f16] [--length 129024] --gpus … [--port …] [--run-id …]`: 그 조합·KV 조건으로 S1·S2·S3 세 시도(길이 `--length`, 위치 인덱스 2, 반복 0)를 결과 폴더 `placement_<combo>_gpus<번호들을 -로>` (예 `placement_C2_gpus0-1`)에 실행. dry-run과 같은 실행 장치(job_meta 잠금, 서버 점검, K/V 확인, 잘림 확인)를 쓰고, GPU 기록만 **200 ms** 간격. 끝나면 `placement.json`을 쓰고 출력:
    - `gpus`: 번호마다 `{index, uuid, name, total_mib, first_mib, peak_mib, headroom_mib = total − peak}`
    - `trials`: 시도마다 `{scenario, prompt_tokens, prompt_per_second, seconds = tokens_evaluated / prompt_per_second, valid, correct}`
    - `ok` = 세 시도 모두 유효하고 모든 카드의 `headroom_mib ≥ PLACEMENT_MIN_HEADROOM_MIB (1024)`. 종료 코드: `ok`면 0, 아니면 1 (메시지에 여유가 모자란 GPU 번호 또는 실패한 시도, 그리고 "send placement.json home")
  - 분석은 `placement_*` 폴더를 읽지 않는다 (`kv_mismatch` 다시 재기 규칙에도 안 들어감)

- [ ] **Step 1: 실패하는 테스트**
```python
def test_gpu_uuids_in_selected_order(monkeypatch):        # fixture nvidia_smi_gpus_uuid.csv
    assert memory.gpu_uuids((2, 0)) == [UUID_2, UUID_0]
def test_server_env_uses_uuids():
    env = server_env({}, gpus=(0, 1), uuids=("GPU-a", "GPU-b"))
    assert env["CUDA_VISIBLE_DEVICES"] == "GPU-a,GPU-b" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
def test_server_env_uuid_count_mismatch_raises(): ...
def test_run_passes_uuids_and_records_them(...):          # fake server env captured: CUDA_VISIBLE_DEVICES == UUIDs of 0,1; job_meta gpu_uuids; resume on (2,3) still allowed
def test_gpu_peaks_per_gpu():                             # rows for GPU 0 and 1 interleaved -> {0: (first, peak, total), 1: ...}
def test_placement_report_flags_low_headroom(tmp_path):   # GPU 1 peak = total - 500 -> ok False, message names GPU 1
def test_placement_check_cli_three_trials_on_pair(...):   # fake server; folder placement_C2_gpus0-1; placement.json; sampler interval 200; exit 0
def test_analysis_ignores_placement_folder(...)
```
- [ ] **Step 2:** 새 테스트 FAIL 확인
- [ ] **Step 3:** 구현
- [ ] **Step 4:** PASS, 전체 `pytest -q -W error` → PASS
- [ ] **Step 5:** 커밋 `feat: pass GPUs by UUID; placement-check for the longest condition` (Claude 줄 없음)

---

### Task 16: 메모리 곡선을 실험 단계와 실제 긴 요청의 최대치로 (12-B)

**Files:**
- Modify: `memcliff/config.py` (`MEMORY_CURVE_CTXS` 등), `memcliff/memory.py` (`MemPoint`, `measure_memory_curve`), `memcliff/cli.py` (`memory-curve`가 과제 파일을 읽음), `memcliff/analysis.py` (맞춤 직선·H5·H6), `docs/preregistration.md` (3-5, 3-6절)
- Test: `tests/test_memory.py`, `tests/test_cli.py`, `tests/test_analysis.py`

**Interfaces:**
- config: `MEMORY_CURVE_CTXS = tuple(sorted(ctx_ladder()))` = `(4096, 6144, 10240, 18432, 34816, 67584, 100352, 131072)` (실험의 서버 최대 길이 단계 = 문서 길이 + 2,048). `MEMORY_LONG_SCENARIO = Scenario.S1`, `MEMORY_LONG_DEPTH_IDX = 2`, `MEMORY_LONG_REP = 0`, `PEAK_SAMPLE_MS = 200`, `MEMORY_LONG_N_PREDICT = 8`
- `MemPoint`에 필드 4개를 **맨 뒤에** 추가 (기본 None, 옛 파일도 읽힘): `peak_mib: int | None` (긴 요청 동안과 직후의 GPU 사용 최대치), `long_status: str | None` (`"ok"` | `"oom"` | `"error"` | `"kv_mismatch"`; 서버가 안 뜬 점은 None), `long_tokens: int | None` (`tokens_evaluated`), `long_seconds: float | None`
- `measure_memory_curve(..., long_prompts: Mapping[int, tuple[str, int]] | None = None, sampler: Callable[[Path], ContextManager[GpuSampler]] | None = None)` — `long_prompts[ctx] = (prompt, prompt_tokens)`. 점의 `status == "ok"`이고 그 ctx의 프롬프트가 있으면, 기존 3회 읽기 뒤에 곡선 GPU의 200 ms 기록을 `log_dir/<combo>_<kv>_<ctx>.gpu.csv`로 켜고 `/completion`(그 프롬프트, `n_predict = MEMORY_LONG_N_PREDICT`, temperature 0, `cache_prompt: false`)을 한 번 보낸 뒤 기록을 끄고, 기록의 최대치와 직후 한 번 읽은 값 중 큰 값을 `peak_mib`로. `long_status`: 2xx이고 잘리지 않았고 `tokens_evaluated`가 `prompt_tokens ± runner.TOKEN_TOLERANCE`(±2, 시도와 같음; 검토 후 고침)이면 `"ok"`; 요청 실패 뒤 서버 로그에 메모리 부족 문구가 있거나(기존 OOM 판정 문구) 서버 프로세스가 아무 설명 없이 죽었으면 `"oom"`, 메모리 부족이 아닌 `CUDA error` 줄이 있으면 `"error"`(검토 후 추가); 요청 뒤 K/V 재확인이 어긋나면 `"kv_mismatch"`; 그 밖은 `"error"`. 점의 `status`(서버 띄우기 결과)는 바꾸지 않는다
- CLI `memory-curve`: `--tasks-dir`(조건 실행과 같은 기본값)의 그 모델 과제 파일에서 `(S1, 길이 = ctx − CTX_HEADROOM, 위치 2, 반복 0)` 과제를 찾아 `long_prompts`를 만든다. 과제 파일이 없거나 길이가 빠졌으면 `SetupError("… run gen-tasks first")`
- analysis:
  - 맞춤 직선·H6에 쓰는 점: `status == "ok"` **그리고** `long_status == "ok"`; 사용량 = `peak_mib − idle_mib` (`loaded_mib`는 표에만)
  - `fit_length_detail(points, gpu_gib, reserve_gib) -> tuple[int, bool]` — (ctx, extrapolated). `extrapolated`는 자른 뒤의 ctx가 맞춤에 쓴 점들의 ctx 범위 [최소, 최대] 밖이면 True. `fit_length`는 ctx만 돌려주는 기존 함수로 유지
  - 맞춤 표와 H5 표의 행마다 `extrapolated` 열. 요약에서 True인 행은 "외삽 / extrapolated"로 표시
  - 메모리 절에 `long_oom` 목록: `status == "ok"`인데 `long_status == "oom"`인 점 ("서버는 뜨지만 그 길이 문서를 처리하지 못함")
- 사전 등록 3-5절: 점은 서버 최대 길이 단계 8개, 각 점에서 실제 긴 요청 1회의 최대 사용량을 쓴다, 측정한 ctx 범위 밖의 값은 "외삽"으로 표시. 3-6절(H6): 같은 최대 사용량 기준

- [ ] **Step 1: 실패하는 테스트**
```python
def test_memory_curve_ctxs_are_the_ladder():
    assert MEMORY_CURVE_CTXS == (4096, 6144, 10240, 18432, 34816, 67584, 100352, 131072)
def test_long_request_records_peak(tmp_path):     # fake post 200 + fake sampler rows 5000, 7200, 6100 (GPU 0) -> peak_mib 7200, long_status "ok"
def test_long_request_oom_marks_point(tmp_path):   # post raises, log gets the OOM text -> long_status "oom", status "ok"
def test_long_request_truncated_is_error(tmp_path)
def test_no_long_request_when_load_failed(tmp_path):  # status "oom" at load -> long_status None, post not called for it
def test_cli_memory_curve_builds_prompts_from_tasks(...):   # S1, depth 2, rep 0 at each ctx - 2048
def test_cli_memory_curve_without_tasks_says_gen_tasks(...)
def test_fit_uses_peak_and_skips_long_oom():
def test_fit_extrapolated_flag():   # ok points up to 67584: 24 GiB -> extrapolated True; a size inside -> False
def test_h6_uses_peak():
```
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현과 사전 등록 3-5·3-6절 수정
- [ ] **Step 4:** PASS, 전체 `pytest -q -W error` → PASS
- [ ] **Step 5:** 커밋 `feat: memory curve on the ctx ladder with a real long request and peak memory` (Claude 줄 없음)

---

### Task 17: 칸 단위 확증 검정, H3 상호작용, 같은 ctx 짝짓기, 칸마다 다른 글 (12-B)

**Files:**
- Modify: `memcliff/haystack.py`, `memcliff/special_docs.py`, `memcliff/tasks.py`, `memcliff/analysis.py`, `docs/preregistration.md` (2절 표, 3-1, 4-1, 4-2, 9절, 5절 알려진 한계 뒤 한계 한 줄)
- Test: `tests/test_haystack.py`, `tests/test_special_docs.py`, `tests/test_tasks.py`, `tests/test_analysis.py`

**Interfaces:**
- 문서 시작점:
  - `haystack.slot_start(depth_idx: int, rep: int, n_sources: int) -> int` = `(depth_idx * REPS + rep) * n_sources // (len(DEPTHS) * REPS)`
  - `Haystack.filler(start, n_tokens)`, `Haystack.build(needle_sentence, target, depth, start, wrap=…, extra=…)`, `build_document(essays, needle_sentence, body_tokens, depth, start, tok)`: 네 번째 인자는 이제 **시작 소스 번호** `start` (반복 번호가 아님)
  - `build_lookalike_document(essays, target, body_tokens, depth, start, tok, seed=SEED, hay=None)`, `build_log_document(log_lines, target_line, body_tokens, depth, start, tok, hay=None)` (로그는 시작 줄 번호). `log_start_line`은 없앤다
  - `build_tasks`: 에세이 문서(S1·S2·S3·S3c·S4)는 `slot_start(d, r, len(essay_hay.sources))`, 로그 문서(S6)는 `slot_start(d, r, len(log_hay.sources))`. 같은 칸은 모든 길이에서 같은 시작점 ("같은 판")
- 검정 (analysis):
  - `sign_flip_p(d: Sequence[int]) -> float` — 칸별 합 dᵢ에 대해 S = Σεᵢdᵢ (εᵢ = ±1 같은 확률)의 정확 분포로 양측 p = P(|S| ≥ |Σdᵢ|). 정수 합 분포를 차례로 합성해서 계산 (2²⁵ 열거 없이). 비었거나 모두 0이면 1.0
  - `slot_bootstrap_ci(d: Sequence[int], n: Sequence[int], reps: int = 10_000, seed: int = SEED) -> tuple[float, float]` — 칸을 복원 추출해 Σd/Σn의 2.5·97.5 백분위. `np.random.default_rng(seed)`. 칸이 없으면 (nan, nan)
  - `_pairs`: `ctx` 열이 있으면 두 시도의 `ctx`가 다른 쌍은 뺀다 (한쪽이라도 비었으면 다름으로 봄). `run_comparison` 결과에 `dropped_ctx_mismatch: int`, `ctx_mismatch_lengths: list[int]`
  - `run_comparison` 결과: `p` = 칸(`depth_idx`, `rep`)별 Σ(correct_a − correct_b)의 `sign_flip_p`, `n_slots`, `diff` = 성공률 차이(쌍 기준), `diff_ci_low/high` = `slot_bootstrap_ci`, `p_pairs_mcnemar` = 쌍을 독립으로 본 맥니마 (참고용, 판정에 안 씀). `b`, `c`, `rate_a`, `rate_b`는 그대로
  - `InteractionComparison(name, combo, kv_base, kv_test, scen_x, scen_y, direction, description)`와 `run_interaction(df, cmp, oom=None, lengths=LENGTHS) -> dict` — 같은 (길이, 위치, 반복)의 네 시도(scen_x·scen_y × kv_base·kv_test)가 모두 유효하고 `ctx`가 하나로 같은 묶음만. x = (x_base − x_test) − (y_base − y_test). 칸별 Σx로 `sign_flip_p`, `diff` = x의 평균(= 해시 하락 − 구절 하락)과 `slot_bootstrap_ci`, `drop_x`, `drop_y`(하락률), `n_quads`, `n_expected` (200), 빠진 수(메모리 부족·무효·ctx 불일치). `direction_ok` = 평균 x의 부호가 `direction`과 같음
  - `CONFIRMATORY`: H2(쌍, 600), **H3 = `InteractionComparison("H3", "C1", "f16-f16", "q4_0-q4_0", "S3", "S3c", +1, …)`** (200묶음), H4(쌍, 200). `confirmatory_tests`는 평가 불가 규칙(등록 수의 절반 미만)·Holm·판정을 지금처럼
  - 탐색에 `H3 level [q4_0-q4_0]: S3c vs S3` (예전 H3 비교) 추가. 탐색 비교도 같은 `run_comparison`(칸 단위 p, 참고 맥니마)
  - `onset_length`는 길이 하나(칸마다 쌍 1개)에서 맥니마 그대로 (이때 칸 단위 검정과 같음), 같은 ctx 규칙 적용
- 사전 등록 (한국어, 기존 문체):
  - 2절 표: H2 가설 "4비트 압축은 성공률을 낮춘다 (S1·S2·S3, 모든 길이 합산)", 믿을 수 있는 길이의 순서(4비트 ≤ 8비트 ≤ 압축 없음)는 기술. H3 가설 "4비트 압축은 무작위 값(해시)을 같은 토큰 수의 구절보다 더 크게 해친다", 판정은 상호작용 검정
  - 4-1: 칸 단위 부호 뒤집기 정확 검정(양측)으로 다시 쓰기. 등록 단위 H2 600쌍, H3 200묶음, H4 200쌍, 칸 25개. 같은 ctx끼리만. 맥니마는 참고. 평가 불가·Holm·판정 규칙은 그대로
  - 4-2: 효과 크기 신뢰구간 = 칸 부트스트랩 (10,000회, 시드 20261208). Agresti–Min은 길이별 비교에만
  - 3-1: 위치별 지도는 칸마다 다른 글 위의 비교라 기술로만
  - 9절: 문서 시작점 = 칸 번호(위치 × 5 + 반복) × 소스 수 ÷ 25 (에세이: 에세이 번호, S6: 로그 줄 번호)
  - 한계: 128K 문서는 말뭉치(에세이 49편, 약 11만 단어) 대부분을 읽으므로 긴 길이에서는 칸끼리 글이 겹친다; 남은 의존성은 검정이 다 없애지 못한다

- [ ] **Step 1: 실패하는 테스트**
```python
def test_slot_start_distinct_and_spread():   # n_sources=49: 25 distinct, slot 0 -> 0, increasing
def test_same_slot_same_start_across_lengths(...):   # build_tasks S1: (d=1, r=2) at 2048 and 8192 begin with the same text; (d=0, r=2) begins differently
def test_log_document_starts_at_slot_line(...)
def test_sign_flip_exact_small():
    assert sign_flip_p([1, 1, 1]) == pytest.approx(0.25)
    assert sign_flip_p([2, 1]) == pytest.approx(0.5)
    assert sign_flip_p([]) == 1.0 and sign_flip_p([0, 0]) == 1.0
def test_sign_flip_matches_enumeration():    # 12 random ints in [-24, 24] vs brute force over 2**12
def test_slot_bootstrap_deterministic_and_covers_estimate():
def test_pairs_with_different_ctx_dropped_and_counted():
def test_h2_slot_p_larger_than_pair_mcnemar():   # all failures inside 3 slots: slot-level p > p_pairs_mcnemar
def test_h3_interaction_supported_when_hash_drops_more():   # S3 1->0, S3c 1->1 in every quad: p tiny, direction_ok, n_quads 200
def test_h3_interaction_null_when_both_drop_equally():      # x = 0 everywhere -> p == 1.0
def test_old_h3_level_is_exploratory():
def test_confirmatory_rows_and_holm():        # H2, H3, H4; not-evaluable rule unchanged
```
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현과 사전 등록 수정
- [ ] **Step 4:** PASS, 전체 `pytest -q -W error` → PASS
- [ ] **Step 5:** 커밋 `feat: slot-level confirmatory tests, H3 interaction, same-ctx pairs, slot-spread documents` (Claude 줄 없음)

## 실행 순서와 일정
Task 12 → 15 → 13 → 16 → 17 → 14 (15는 12와 같은 파일을 이어서 고치고, 14의 문서가 앞 작업의 옵션·규칙 이름을 씀). 끝나면 전체 검토 1회, 합치기, GitHub에 올리기. 그 뒤 서버에서 실행 순서서 0단계부터. 본 실험 일정은 서버의 `placement-check`와 dry-run에서 잰 속도로 집에서 다시 계산한다 (12-B).

---

# 추가 계획 2 (2026-11-17): 심사 의견 반영 (설계 12-C)

**Spec:** `docs/design.md` 12-C절 (승인 2026-11-17), 심사 의견 원문은 볼트 `심사 의견 (Fable, 2026-11-17).md`
**순서:** Task 18 → 19 → Fable 코드 평가(전체 검토 겸) → 합치기
**Global Constraints:** 앞 추가 계획의 것 그대로 + 아래
- 단계 6(S4) 없음. 단계 배정: 쌍 A(GPU 0·1, 포트 8090) 1 → 5, 쌍 B(GPU 2·3, 포트 8091) 2 → 4 → 3
- 확증 검정 3개(H2·H3·H4)와 그 방법(칸 단위 부호 뒤집기, Holm)은 바꾸지 않는다
- 커밋에 Claude 줄 없음

### Task 18: 단계 6 삭제, GPU 한 장 재현성, 분석 보강

**Files:** `memcliff/config.py`, `memcliff/cli.py` (`rerun-subset`), `memcliff/analysis.py`, `docs/preregistration.md`의 해당 절, 테스트

**Interfaces / 내용:**
- `PHASES`에서 단계 6 삭제 (S4 생성 코드는 남김; `gen-tasks`는 단계에 쓰이는 시나리오만 만들므로 S4 과제를 만들지 않음). `run --phase 6`은 argparse 선택지에서 빠짐
- `rerun-subset --kvs <조건들>`(기본: 지금처럼 f16-f16과 q4_0-q4_0): `--gpus`가 한 장이면 결과 폴더 `rerun_1gpu`, 두 장 이상이면 `rerun` (지금과 같음). 실행 순서서용 두 명령: `rerun-subset --kvs f16-f16 --gpus 0,1`, `rerun-subset --kvs q4_0-q4_0 --gpus 0`
- 분석:
  - `reproducibility`는 `rerun`만 (같은 쌍 재실행). 새 `split_invariance`: `rerun_1gpu`의 출력이 원래(쌍) 시도와 글자까지 같은 비율, 조건별 n과 함께
  - **H1**: 판정 곡선 = C1 S3 f16-f16, C1 S3 q4_0-q4_0. 결과에 `h1_judged`(두 곡선의 절벽 여부와 위치)와 `h1_all`("곡선 N개 중 M개에 절벽")
  - **믿을 수 있는 길이 구간**: `reliable_length_interval(df_curve, reps=10_000, seed=SEED) -> (lo, hi)` — 칸(위치, 반복)을 복원 추출해 길이별 성공률을 다시 내고 믿을 수 있는 길이를 다시 계산, 2.5·97.5 백분위 길이. 곡선 표에 `reliable_lo`, `reliable_hi`
  - **H3 민감도**: f16-f16에서 S3·S3c가 둘 다 맞은 (길이, 위치, 반복)만, q4_0-q4_0의 S3 대 S3c 성공을 칸 단위 부호 뒤집기로 비교. 탐색 표시, 이름 `H3 sensitivity`. 등록 검정과 방향·유의가 다르면 `scale_dependent: true`
  - **8비트 판정**: C1 q8_0-q8_0 대 f16-f16(S1+S2+S3 합산)의 차이(f16 − q8)의 칸 부트스트랩 95% 구간 상한 < 0.05이면 `"equivalent_within_5pp"`, 아니면 `"undetermined"`. `EQUIVALENCE_MARGIN = 0.05`
  - **H5**: `GPU_SIZES_GIB = (8, 12, 16)`. 시나리오는 S1과 S3 각각. `verdict_vs_f16` 3분류를 없애고 `gap = fit_doc_length − reliable_length`(그리고 f16 대비 같은 값)를 보고
  - **H6**: `H6_SUPPORT_BELOW = 0.9`; 비율 < 0.9일 때만 지지
  - **H7**: 판정(50% 기준) 삭제, 실패 모양 분포만
  - **H8**: 탐색 문장 "Gemma가 압축에 더 민감" — C3와 C1의 (q4의 믿을 수 있는 길이 ÷ f16의 믿을 수 있는 길이) 비율을 나란히, `gemma_more_sensitive: bool | None`
  - **H4 실패 모양**: `refusal + wrong_value` 묶음 대 `partial`, 그리고 실패 시도의 `char_match` 분포(0.1 간격 10칸 히스토그램)를 조건별로
- 사전 등록: 위 각 항목의 정의 문장 (해당 절만; 구조 정리는 Task 19)

**테스트 (이름과 핵심 단언):**
```python
def test_phase_6_removed(): assert [p.number for p in PHASES] == [1, 2, 3, 4, 5]
def test_rerun_single_gpu_folder(...): # --gpus 0 -> results/<run>/rerun_1gpu; --gpus 0,1 -> rerun
def test_split_invariance_rate(): ...
def test_h1_judged_on_s3_curves(): ...
def test_reliable_length_interval_deterministic_and_brackets_point(): ...
def test_h3_sensitivity_uses_f16_both_correct_quads(): ...
def test_8bit_equivalence_margin(): # CI upper 0.04 -> equivalent; 0.06 -> undetermined
def test_h5_sizes_and_gap(): ...
def test_h6_needs_ratio_below_09(): ...
def test_h7_no_threshold_verdict(): ...
def test_h4_grouping_and_char_match_histogram(): ...
```
커밋 `feat: analysis per the 12-C review (H1 curves, intervals, equivalence, split invariance); drop phase 6`

### Task 19: 사전 분석 계획 정리와 실행 순서서 갱신

**Files:** `docs/preregistration.md` (→ 이름은 그대로 두되 제목·본문 용어를 "사전 분석 계획"으로), `docs/design.md`, `docs/runbook.md`, `tests/test_docs.py`

**내용:**
- 사전 분석 계획을 **핵심(1~5절: 무엇을 재는가, 가설과 판정, 정의, 검정, 채점 요약)** 과 **부록(데이터 처리·운영 규칙: kv_mismatch 다시 재기, ctx 사다리, shared_gpu, 환경 변수, GPU UUID, 채점 세부 예외 등)** 으로 나눈다. 규칙의 내용은 바꾸지 않고 옮기기만 한다. 핵심 본문에는 운영 규칙 대신 한 줄씩 ("대체 경고가 난 조건은 무효로 하고 그 조건 전체를 다시 잰다", "모든 조건은 131,072로 시작하며, 줄어들면 멈추고 집에서 확인한다")
- "사전 등록" → "사전 분석 계획(실험 전 커밋으로 고정)". 코드의 메시지·변수 이름은 그대로 (문서만)
- 낡은 숫자 고치기: 설계 3절의 3090 VRAM 표와 "15개 조건 중 14개"는 "(초기 계획, 12-A로 대체)"로 표시, 검정력 문장은 24%p로 통일, 6-1-1 실행 순서와 6-6 규모 어림을 12-C 기준(단계 1~5, 쌍 배정)으로
- 실행 순서서: 단계 배정 A 1 → 5, B 2 → 4 → 3; `rerun-subset` 두 명령; S4·단계 6 언급 삭제
- `tests/test_docs.py`: 실행 순서서에 `--phase 6`이 없고 `rerun-subset --kvs q4_0-q4_0 --gpus 0`이 있음; 사전 분석 계획에 "부록"과 "사전 분석 계획"이 있음
커밋 `docs: preregistered analysis plan split into core and appendix; runbook for the 12-C plan`

### Task 20: 코드 평가 반영 (실험 전 필수 3개 + 권장 4개)

**Spec:** 볼트 `코드 평가 (Fable, 2026-11-17).md` 2·3·5절, 사용자 결정 2026-11-17 ("모두 반영"). AI 흔적 정리(4절 표)는 실험 뒤 — 이 작업에서 하지 않는다.

**Files:** `memcliff/cli.py`, `memcliff/runner.py`, `memcliff/server.py`, `memcliff/tokenizer.py`, `memcliff/memory.py`, `memcliff/config.py`, `docs/runbook.md`, `docs/preregistration.md`(부록 B의 해당 문장 + 변경 기록 한 줄), 테스트

**내용:**
1. **서버 최대 길이 사다리 끄기**: `run`·`rerun-subset`·`copy-check`·`dry-run`·`placement-check`는 `CTX_SIZE`(131072) 하나로만 시작한다. 시작 실패(OOM)나 실행 중 OOM이면 그 조건에 줄인-ctx 기록을 남기지 않고 상태 줄 `oom`으로 끝내고 다음 조건으로 간다(재개하면 다시 시도). 지금 동작(사다리)은 `--allow-reduced-ctx`를 줄 때만. `--retry-oom`의 의미를 이에 맞게 정리하거나, 사다리 전용이면 `--allow-reduced-ctx`와 함께일 때만 받는다. 메모리 곡선은 원래 ctx마다 따로 재므로 그대로. 테스트: `test_run_oom_at_full_ctx_records_nothing_and_resume_retries`, `test_allow_reduced_ctx_keeps_ladder`
2. **커밋 비교를 경고로**: `JOB_META_KEYS`에서 `repo`를 비교 대상에서 빼고 기록만 한다(재개 시 다르면 경고 한 줄: 이전·현재 커밋). 시도 기록(stamp)과 상태 줄에 `repo_commit`(짧은 SHA, dirty 표시 포함)을 넣는다. 과제·모델·빌드·llama-server 버전·env_vars·GPU 비교는 그대로. 사전 분석 계획의 "커밋되지 않으면 실행 거부" 규칙(사전 분석 계획 파일 자체의 커밋 확인)은 그대로. 테스트: `test_resume_after_code_change_warns_and_continues`, `test_trial_records_carry_repo_commit`
3. **프록시 우회**: 127.0.0.1 llama-server로 가는 모든 HTTP 호출(server 상태 확인, runner 요청, tokenizer, memory 곡선)이 환경의 프록시를 쓰지 않게 한다 (공용 `requests.Session`에 `trust_env = False`, 또는 호출마다 `proxies={"http": None, "https": None}`). 테스트: `test_local_calls_ignore_http_proxy` (환경에 `http_proxy`를 두고 요청 객체가 프록시 없이 나가는지)
4. **잠금 실패**: `flock`이 `BlockingIOError` 말고 다른 `OSError`(NFS의 ENOLCK 등)를 내면 경고 한 줄 후 잠금 없이 진행. 테스트 하나
5. **단계 1 순서**: 단계 1의 KV 조건 순서를 f16-f16 → q4_0-q4_0 → q8_0-q8_0으로 (확증 데이터 먼저). 다른 단계의 순서는 그대로
6. **요청 시간 제한 옵션**: 조건 실행 명령에 `--request-timeout SECONDS`(기본 `REQUEST_TIMEOUT_S` 1800). job_meta에 기록하되 비교하지 않음
7. **메모리 곡선**: nvidia-smi 읽기 실패·시간 초과는 3회 재시도(1초 간격) 후에도 실패하면 그 점을 `status "error"`로 기록하고 다음 점으로(전체 중단 없음). 같은 `--run-id`로 다시 실행하면 이미 `ok`·`oom`으로 기록된 (kv, ctx) 점은 건너뛴다(`error` 점은 다시 잰다). 테스트 2개
8. **실행 순서서**: 셸 설정 줄에 `export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost` 추가. V100의 Llama에서는 `--capture-fallback`이 "no line matched FALLBACK_RE"를 내는 것이 정상이라고 적기(대체 경고 줄로 FALLBACK_RE를 좁히는 단계는 C3에서 경고가 나올 때만). 결과 해석 메모: "V100에서는 K·V를 저장은 양자화 그대로, 계산은 임시 f16으로 바꿔 함". 포트를 다른 사용자가 쓰면 그 쌍의 `--port`를 다른 번호로 일관되게 바꾸기. 배치 점검에 4비트 한 줄(`placement-check --combo C1 --kv q4_0-q4_0 --gpus 0,1 --port 8090`) 추가. `--allow-reduced-ctx`는 쓰지 않는다고 적기. 0단계에 `free -g`. 줄인-ctx 멈춤 안내(예전 10번 항목)는 새 동작(oom으로 끝남 → 집으로 연락)에 맞게 고치기
9. 사전 분석 계획 부록 B: ctx 사다리 문장을 "본 실행은 131,072 하나, 메모리 부족이면 기록 없이 멈춤"으로, 커밋 비교 문장을 "기록·경고"로. 변경 기록 한 줄(2026-11-17, 코드 평가 반영)

**커밋:** `fix: no reduced-ctx data in runs, code changes warn on resume, local calls bypass proxies; runbook` (Claude 줄 없음)

### Task 21: 72시간 상한 — 핵심과 우선순위 단계, 단계 목록 실행 (설계 12-D)

**Spec:** `docs/design.md` 12-D절 (승인 2026-11-17). Task 20 뒤에 한다.

**Files:** `memcliff/config.py` (`PHASES`), `memcliff/cli.py` (`run --phases`, `gen-tasks`의 S1), `memcliff/analysis.py` (단계 번호에 기대는 곳이 있으면), `docs/preregistration.md`, `docs/design.md` 6-1-1·6-6, `docs/runbook.md`, 테스트

**내용:**
- `PHASES`를 12-D의 순서로 다시 정의: 1 (C1 × f16-f16·q4_0-q4_0·q8_0-q8_0 × S1·S2·S3·S3c, Task 20의 KV 순서 유지), 2 (C1 × q4_0-f16·f16-q4_0 × S3), 3 (C3 × f16-f16·q4_0-q4_0 × S3), 4 (C1 × f16-f16·q4_0-q4_0 × S6), 5 (C2 × f16-f16·q4_0-q4_0 × S3), 6 (C1 × q8_0-q4_0 × S3), 7 (C1 × q4_0-f16·f16-q4_0 × S1·S2), 8 (C3 × f16-f16·q4_0-q4_0 × S1·S2). `CORE_PHASES = (1, 2)`
- 확증 검정 3개와 탐색 비교가 쓰는 데이터는 그대로 1·2단계에 있다. 탐색 비교 목록은 있는 데이터로만 만들어지므로(지금처럼) 빠진 단계는 조용히 빠진다. H8은 3단계(C3 S3)만으로 판정할 수 있어야 한다
- `gen-tasks`: 메모리 곡선의 긴 요청이 S1을 쓰므로, 모든 모델에 대해 단계가 쓰는 시나리오 + **S1**을 만든다 (C2·C3도 S1 과제가 생김)
- `run --phases 1,3,5` (쉼표 목록, `--phase N`과 함께 쓰지 않음): 적힌 순서대로 단계마다 지금의 `run --phase N`과 똑같이 실행 (단계마다 자기 결과 폴더·잠금·job_meta). 한 단계가 오류 상태로 끝나도 다음 단계로 가고, 끝에 단계별 결과를 한 줄씩 요약. Ctrl-C / SIGTERM이면 전체를 멈춤. 이미 다 끝난 단계는 "already complete"로 건너뜀
- 사전 분석 계획: 72시간 상한, 핵심과 우선순위 목록, **자르는 규칙**(배치 점검·dry-run 속도만으로 실험 전에 정해 기록, 결과를 보고 바꾸지 않음), 하지 않는 조건 목록. 변경 기록 한 줄
- 설계 6-1-1(실행 순서)·6-6(규모 어림)을 12-D 기준으로
- 실행 순서서: 9단계를 "집에서 받은 단계 목록으로 쌍마다 `run --phases …` 한 명령"으로. 예: A `--phases 1`, B `--phases 2,3,4` (실제 목록은 8-3단계에서 집에서 정함). 72시간 계산에 메모리 곡선·재현성 확인 시간이 들어간다고 적기. 시간이 넘으면 `kill -INT`로 멈춰도 재개 가능
- 테스트: `test_phases_follow_12d_priority`, `test_core_phases`, `test_gen_tasks_always_builds_s1`, `test_run_phases_runs_in_order_and_continues_after_error`, `test_run_phases_skips_complete_phase`, `test_run_phase_and_phases_exclusive`, 실행 순서서 문구 확인

**커밋:** `feat: core and priority phases for the 72-hour budget; run --phases` (Claude 줄 없음)
- (추가) 설계 문서에 남은 서버 최대 길이 사다리 설명(본 실행에서 줄여 계속 잼)을 Task 20의 새 동작(131,072 하나, 메모리 부족이면 기록 없이 멈춤, `--allow-reduced-ctx`로만 사다리)에 맞게 고친다

- (사용자 결정 2026-11-17, Task 21에 반영됨) 위 단계 구성은 다음으로 바뀌었다: 핵심 = 1 (C1 × f16-f16·q4_0-q4_0 × S1·S2·S3·S3c, 쌍 A), 2 (C1 × q8_0-q8_0 × 같은 네 시나리오, 쌍 B 먼저), 3 (C1 × q4_0-f16·f16-q4_0 × S3, 쌍 B 다음); 추가 = 4 C3 S3, 5 C1 S6, 6 C2 S3, 7 K8V4 S3, 8 H4 S1·S2, 9 C3 S1·S2 (모두 f16-f16·q4_0-q4_0, 7은 q8_0-q4_0, 8은 q4_0-f16·f16-q4_0). 상한 80시간, 계획은 72시간 안쪽. 추가 단계는 핵심 뒤 따로, 남은 시간만으로 고름

### Task 22: 쌍 B가 먼저 끝나면 GPU 2·3에서 메모리 곡선과 한 장 재현성 (실행 순서서)

**Files:** `docs/runbook.md`, `tests/test_docs.py` (필요하면 `docs/preregistration.md`의 실행 순서 문장 한 줄)

**내용:**
- 쌍 B(단계 2·3, 6묶음)가 쌍 A(단계 1, 8묶음)보다 먼저 끝나므로, B가 끝나면 쌍 A를 기다리지 않고 GPU 2·3에서 동시에:
  - GPU 2: `memory-curve --combo C1 --gpu 2 --port 8092` (C1만. C2·C3 곡선은 그 모델의 추가 단계 4·6을 돌릴 때만, 추가 단계 실행 때)
  - GPU 3: `rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093` (한 장 대 쌍 비교)
- 쌍 A가 끝나면 GPU 0·1에서 `rerun-subset --kvs f16-f16 --gpus 0,1 --port 8090` (같은 쌍 재현성)
- 포트 8092·8093을 쓰는 이유 한 줄 (쌍 A가 8090을 쓰는 중). 메모리 곡선은 고른 GPU만 읽으므로 옆 GPU에서 다른 실험이 돌아도 값이 섞이지 않는다는 한 줄
- 10·11·12단계 순서와 제목을 이에 맞게 고치고, 72시간 계획 계산에 "메모리 곡선·재현성은 쌍 B의 남는 시간에 들어감"을 반영
- 모든 명령은 `python -m memcliff <cmd> --help`와 맞춘다 (`memory-curve --gpu`, `--port` 확인)
- `tests/test_docs.py`: 바뀐 명령 문자열로 확인 문구를 고친다 (예: `memory-curve --combo C1 --gpu 2`, `rerun-subset --kvs q4_0-q4_0 --gpus 3`)

**커밋:** `docs: run the memory curve and one-GPU rerun on pair B's GPUs once its core phases end` (Claude 줄 없음)

### Task 23: 80시간 규칙 확정과 마무리 수정 (Task 21·22 검토 반영)

**Files:** `docs/preregistration.md`, `docs/design.md`, `docs/runbook.md`, `memcliff/analysis.py`, `memcliff/cli.py`, 테스트

**내용:**
1. **80시간 규칙 (사용자 결정 2026-11-17)**: 핵심 단계(1·2·3), C1 메모리 곡선, 재현성 확인(한 장 q4, 같은 쌍 f16)은 80시간을 넘더라도 끝까지 돌린다(느린 경우 어림: 초당 300토큰에서 약 71시간). 80시간 상한은 추가 단계(4~9)만 자른다: 80시간이 되면 진행 중인 추가 단계를 `kill -INT`로 멈추고, 받은 만큼만 실제 n과 함께 기술한다. "핵심은 먼저 돌므로 그 전에 끝나 있다"는 단정 문장을 모두 이 규칙으로 바꾼다 (사전 분석 계획 1절 근처의 72·80시간 문장, 설계 6-1-1·12-D, 실행 순서서 9·12단계)
2. **H1 "곡선 N개 중 M개"의 범위**: `analysis.py`의 `h1_all` family를 핵심 단계(1·2·3) 데이터의 C1 곡선(S1·S2·S3·S3c)으로 한정해, 추가 단계를 몇 개 돌렸는지에 따라 N이 바뀌지 않게 한다. 모듈 설명과 사전 분석 계획 4-1의 해당 문장도 맞춘다. 테스트: 추가 단계(예: 단계 7·8) 데이터가 있어도 `h1_all`의 N이 같음
3. **`run --phases`의 표시**: `_phase_complete`가 `OSError`도 잡아 그 단계를 "확인 불가"로 표시하고 다음 단계로 간다. 단계 도중에 `SetupError`·`ServerStartError`·`LogParseError`로 멈추면(이미 일부 조건을 돌렸으면) 요약에 "did not run"이 아니라 "stopped:"로 적는다. 테스트 2개
4. **사전 분석 계획의 남은 불일치**: 4-2의 한 장 재현성 예시 명령을 실행 순서서와 같게(`rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093`), 1절의 메모리 곡선 범위를 "C1은 항상, C2·C3는 추가 단계 4·6을 돌릴 때만"으로. 변경 기록에 2026-11-17 행 하나(12-C 뒤의 변경: 코드 평가 반영, 72→80시간 규칙, 핵심 먼저·두 쌍 분할, 추가 단계 순서, 쌍 B GPU에서 곡선·한 장 확인, 이 작업)
5. **서버 과제가 집 과제와 같은지 확인 (실행 순서서 5단계)**: 집에서 같은 코드·같은 llama.cpp b12342·같은 GGUF로 만든 sha256 앞 16자리를 적고, 서버의 `gen-tasks` 출력과 같아야 한다고 쓴다. 다르면 멈추고 집으로. 값:
   - llama31-8b-q4km: S1 `e065adc4ee423526`, S2 `f3aeec038850eb88`, S3 `a0895d8725423f92`, S3c `a3ea3c35cd5e9e7b`
   - gemma3-12b-q4km: S1 `8cda60784b8578dd`, S2 `ec99b1a7d7fe9d61`, S3 `76496a0746fa755e`
   - S6과 llama31-8b-q8은 집에서 만들지 않았으므로 비교하지 않는다 (S6은 Loghub 사용 조건 확인 뒤, 추가 단계 5를 돌릴 때만)
   - 이 작업이 과제 생성 경로(needles, haystack, tasks, special_docs, tokenizer)를 바꾸지 않는지 확인하고 보고한다 (바뀌면 위 값이 무효)

**커밋:** `fix: 80-hour rule, core-only H1 count, run --phases status labels; runbook task hashes` (Claude 줄 없음)


---

## 사후 탐색 (2026-11-19, 등록 실험 1~9를 모두 마친 뒤)

등록된 실험(run1, 단계 1~9)의 결과를 본 뒤 추가하는 **탐색 실험**이다. 등록된 실험의 동작·과제·검정·`analyze` 결과는 하나도 바뀌면 안 된다. 새 결과는 모두 새 `--run-id`(`run_post`, `run_rot`, `run_rep2`)에 쓴다. S7 다중 키 시나리오(단계 15·16)는 다음 묶음(Task 27)에서 구현하지만, 정의와 비교는 지금 `docs/posthoc_plan.md`에 고정한다.

**사후 탐색 공통 제약 (Task 24~26):**
- 등록된 단계 1~9의 정의, 기본값 `gen-tasks`가 만드는 과제 파일(바이트 단위), `TASKS_GENERATOR = 2`, `analyze`의 출력은 바뀌지 않는다
- `docs/preregistration.md`는 고치지 않는다
- 커밋은 사용자 이름으로만, `Co-Authored-By`나 Claude를 언급하는 줄 없음
- 전체 테스트 `.venv/bin/python -m pytest -q -W error` 통과
- 문서는 한국어, 짧고 평이하게
- 재확인 과제 설정: `seed = 20261209`, `doc_shift = 1`
- 회전 끔: 환경 변수 `LLAMA_ATTN_ROT_DISABLE=1` (llama.cpp b12342 `src/llama-kv-cache.cpp`, 양자화 KV에만 하다마드 회전 적용)

### Task 24: 사후 탐색 단계 10~14와 사후 탐색 계획 문서

**Files:** `memcliff/config.py`, `memcliff/cli.py`, `docs/posthoc_plan.md`(새로), `tests/test_config.py`, `tests/test_cli.py`

**내용:**
1. `config.py`
   - `Q4_KVS: tuple[KVSpec, ...] = (KVSpec("q4_0", "q4_0"),)`
   - `PHASES` 끝에 추가 (주석: 사후 탐색 번호와 run-id):
     - `Phase(10, "C3", Q8_KVS, (Scenario.S1,))` — 사후 1, Gemma 8비트 KV × 문장, `run_post`
     - `Phase(11, "C3", K_V_ONLY_KVS, (Scenario.S1,))` — 사후 2, Gemma K만·V만 4비트 × 문장, `run_post`
     - `Phase(12, "C3", F16_Q4_KVS, (Scenario.S1,))` — 사후 4, 재확인(새 과제 `tasks_rep2`), `run_rep2`
     - `Phase(13, "C1", Q4_KVS, _S1_S3C)` — 사후 3, 회전 끔, `run_rot`
     - `Phase(14, "C3", Q4_KVS, (Scenario.S1,))` — 사후 3, 회전 끔, `run_rot`
   - `REGISTERED_PHASES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)`, `POSTHOC_PHASES: tuple[int, ...] = (10, 11, 12, 13, 14)`, `ROTATION_OFF_PHASES: tuple[int, ...] = (13, 14)`, `REGISTERED_RUN_ID = "run1"`, `ROTATION_OFF_VAR = "LLAMA_ATTN_ROT_DISABLE"`
2. `cli.py`
   - `_combo_kvs`(dry-run, memory-curve의 조건 목록)와 `_rerun_kvs`는 `REGISTERED_PHASES`만 본다 → C3 dry-run·memory-curve 조건은 지금처럼 f16-f16, q4_0-q4_0 둘. `_model_scenarios`(gen-tasks)는 지금처럼 모든 단계를 본다
   - `run --phase/--phases`가 10~14를 받는다
   - 사후 단계를 `--run-id run1`(`REGISTERED_RUN_ID`)로 돌리면 그 단계를 시작하지 않는다: `error: phase N is a post-hoc phase (docs/posthoc_plan.md): run it under its own --run-id, not run1`
   - 회전 환경 변수 확인 (단계를 시작하기 전, 단계마다): `ROTATION_OFF_PHASES`의 단계는 `LLAMA_ATTN_ROT_DISABLE`가 `1`일 때만, 그 밖의 모든 단계(등록 단계 포함)는 그 변수가 없거나 `0`일 때만 시작한다. 어기면 `error: phase N needs LLAMA_ATTN_ROT_DISABLE=1 (rotation off, docs/posthoc_plan.md)` 또는 `error: phase N must run with attention rotation on: unset LLAMA_ATTN_ROT_DISABLE`. `run --phases`에서는 그 단계를 "did not run"으로 두고 다음 단계로 간다 (기존 SetupError 처리와 같게)
3. 테스트
   - `test_config.py`: 14행 표, 사후 단계의 트라이얼 수(10: 200, 11: 400, 12: 400, 13: 800, 14: 200, 합 2,000), 등록 단계 합 5,800 그대로, `REGISTERED_PHASES`와 `POSTHOC_PHASES`가 PHASES 번호를 나눔, "q8_0-q8_0은 C1 밖에서는 사후 단계에만"
   - `test_cli.py`: C3 dry-run 조건 2개 그대로, `range(1,10)` 루프를 `REGISTERED_PHASES`로, 사후 단계 + run1 거부, 단계 13을 변수 없이 거부, 단계 10을 `LLAMA_ATTN_ROT_DISABLE=1`로 거부, 단계 1을 `=1`로 거부, `=0`이면 단계 1 허용
4. `docs/posthoc_plan.md` (새로, 한국어). 들어갈 것:
   - 목적과 지위: 등록 실험 뒤 결과를 보고 추가한 탐색 실험. 등록 결과는 그대로이며, 이 문서를 커밋한 뒤에 돌리고 아래 비교만 보고한다
   - 실험 표: 1 Gemma 8비트 KV × S1 (단계 10, `run_post`) / 2 Gemma K만·V만 4비트 × S1 (단계 11, `run_post`) / 3 회전 끔 4비트: Llama × S1·S2·S3·S3c (단계 13), Gemma × S1 (단계 14), `run_rot`, `LLAMA_ATTN_ROT_DISABLE=1` / 4 Gemma S1 재확인, 새 과제 `tasks_rep2` (seed 20261209, doc_shift 1), 단계 12, `run_rep2` / 5 S7 다중 키, Llama·Gemma × f16·q4 (단계 15·16, `run_post`, 다음 묶음)
   - 회전과 f16: b12342는 양자화 KV에만 회전을 적용한다(소스 `src/llama-kv-cache.cpp`, 서버 로그의 `init_rotation` 줄이 f16-f16에는 없음). 그래서 회전 끔 조건은 run1의 f16과 짝짓는다. 확인: `run_rot`에서 C1 dry-run을 돌려 f16-f16 출력이 run1 dry-run과 같은지 집에서 본다
   - 재확인: 같은 과제로 다시 돌리면 출력이 같으므로(재현성 120/120), 바늘(seed)과 문서 시작점(doc_shift)을 바꾼 새 과제로 돈다. 원래 결과와 합치지 않고 나란히 보고한다
   - S7 정의: S2와 같은 문장 틀의 바늘(키와 7자리 숫자) 1개를 그 칸의 깊이에, 키와 숫자가 다른 같은 틀의 방해 바늘 7개를 문서의 다른 위치에 넣는다 (8개가 서로 겹치지 않게 문서 전체에 흩어 놓음, 자세한 위치 규칙은 Task 27). 질문은 목표 키의 숫자. 채점은 S2와 같고, 방해 바늘의 숫자를 답하면 `matched_distractor`로 따로 센다. 길이 8 × 위치 5 × 반복 5
   - 비교 목록 (아래 ID 그대로 Task 26 `POSTHOC_COMPARISONS`):

     | ID | 무리 | A | B |
     | --- | --- | --- | --- |
     | `gemma_q8_vs_f16_S1` | 주 | run_post 단계10 C3 q8_0-q8_0 S1 | run1 단계9 C3 f16-f16 S1 |
     | `gemma_konly_vs_f16_S1` | 주 | run_post 단계11 C3 q4_0-f16 S1 | run1 단계9 C3 f16-f16 S1 |
     | `gemma_vonly_vs_f16_S1` | 주 | run_post 단계11 C3 f16-q4_0 S1 | run1 단계9 C3 f16-f16 S1 |
     | `gemma_konly_vs_vonly_S1` | 주 | run_post 단계11 C3 q4_0-f16 S1 | run_post 단계11 C3 f16-q4_0 S1 |
     | `llama_q4_rotoff_vs_f16_S1S2S3` | 주 | run_rot 단계13 C1 q4_0-q4_0 S1+S2+S3 (회전 끔) | run1 단계1 C1 f16-f16 S1+S2+S3 |
     | `gemma_q4_rotoff_vs_f16_S1` | 주 | run_rot 단계14 C3 q4_0-q4_0 S1 (회전 끔) | run1 단계9 C3 f16-f16 S1 |
     | `gemma_q4_vs_f16_S1_rep2` | 주 | run_rep2 단계12 C3 q4_0-q4_0 S1 (tasks_rep2) | run_rep2 단계12 C3 f16-f16 S1 (tasks_rep2) |
     | `llama_q4_vs_f16_S7` | 주 | run_post 단계15 C1 q4_0-q4_0 S7 | run_post 단계15 C1 f16-f16 S7 |
     | `gemma_q4_vs_f16_S7` | 주 | run_post 단계16 C3 q4_0-q4_0 S7 | run_post 단계16 C3 f16-f16 S7 |
     | `llama_q4_rotoff_vs_roton_S1S2S3` | 보조 | run_rot 단계13 C1 q4_0-q4_0 S1+S2+S3 (회전 끔) | run1 단계1 C1 q4_0-q4_0 S1+S2+S3 |
     | `gemma_q4_rotoff_vs_roton_S1` | 보조 | run_rot 단계14 C3 q4_0-q4_0 S1 (회전 끔) | run1 단계9 C3 q4_0-q4_0 S1 |

   - 검정: 등록 실험과 같은 방법(칸 25개 정확 부호 뒤집기, 칸 부트스트랩 95% 구간). 주 9개에 Holm(α 0.05)을 함께 적고, 보정 전 p도 적는다. 보조 2개는 보정 없이 기술. 모두 "사후 탐색"으로 보고
   - 읽기 규칙 (미리 정함): (1) 재확인(`gemma_q4_vs_f16_S1_rep2`)이 같은 방향(q4 < f16)을 보이지 않으면 Gemma 결과는 "한 번 관찰, 재현 안 됨"으로 보고한다. (2) 회전 끈 4비트가 나빠도 실무 권고(현재 빌드의 4비트 KV)는 바꾸지 않는다. 현재 llama.cpp는 회전이 기본이다. (3) S7은 모델별 비교 하나씩만 보고하고 하위 분석을 덧붙이지 않는다
   - 서버 일정: 1차 (단계 10~14, 두 쌍) → 2차 (단계 15·16, Task 27 뒤)

**커밋:** `feat: post-hoc phases 10-14 and docs/posthoc_plan.md`

### Task 25: 재확인용 과제 — `gen-tasks --seed`, `--doc-shift`

**Files:** `memcliff/tasks.py`, `memcliff/cli.py`, (필요하면 `memcliff/needles.py`, `memcliff/special_docs.py`), `tests/test_tasks.py`, `tests/test_cli.py`

**내용:**
1. 먼저(코드를 고치기 전에) 테스트용 작은 과제 묶음(테스트들이 쓰는 가짜 토크나이저, 짧은 길이)의 sha256을 지금 코드로 계산해 테스트에 고정한다. 고친 뒤에도 기본값으로 만든 결과가 같아야 한다 (서버의 기존 과제 sha256 유지)
2. `build_tasks(..., seed: int = SEED, doc_shift: int = 0)`
   - `seed`는 모든 바늘 생성기(`make_needle`, `make_phrase_needle`, `make_lookalike_needle`, `make_log_needle` 등 `_needle`이 부르는 것)에 그대로 넘긴다
   - `doc_shift`는 에세이 바탕 문서의 시작 소스에 더한다: `start = (slot_start(depth_idx, rep, n_sources) + doc_shift) % n_sources`. S6 로그 문서의 시작 줄은 바꾸지 않는다 (docstring에 적는다)
   - `Task.rep`는 0..REPS-1 그대로 (실행 격자와 분석이 `range(REPS)`를 쓰므로)
3. `gen-tasks --seed N --doc-shift M` (기본 `SEED`, `0`, `doc_shift`는 0 이상)
4. manifest: seed나 doc_shift가 기본값이 아니면 `"seed"`, `"doc_shift"` 키를 쓴다. 둘 다 기본값이면 키를 쓰지 않는다 (지금 manifest와 같은 내용). 이미 manifest가 있는 과제 폴더에 다른 seed/doc_shift로 시나리오를 더 만들려 하면 거부: `error: tasks/<model> was built with seed X, doc_shift Y; use another --tasks-dir`. 키가 없는 manifest는 기본값으로 본다. `--force`도 이 확인을 건너뛰지 않는다
5. `TASKS_GENERATOR`는 2 그대로
6. 테스트: (1) 위 1의 고정 sha256, (2) `seed=20261209`이면 같은 칸의 바늘 값·문장이 기본값과 다름(S1·S2·S3 25칸 모두), 질문 키 집합도 다름, (3) `doc_shift=1`이면 모든 칸의 문서 시작 소스가 기본값과 다름, (4) manifest 키는 기본값이 아닐 때만, (5) 섞기 거부, (6) `gen-tasks --seed --doc-shift`가 build_tasks에 전달됨

**커밋:** `feat: gen-tasks --seed and --doc-shift for a replication task set`

### Task 26: 사후 비교 명령 `analyze-posthoc`, 실행 순서서 14단계

**Files:** `memcliff/posthoc.py`(새로), `memcliff/cli.py`, `docs/runbook.md`, `tests/test_posthoc.py`(새로)

**내용:**
1. `memcliff/posthoc.py`
   - `@dataclass(frozen=True) class Side`: `run_id: str`, `job: str`(예: `"phase9"`), `combo: str`, `kv: str`(예: `"q4_0-q4_0"`), `scenarios: tuple[str, ...]`, `tasks_dir: str`(`"tasks"` 또는 `"tasks_rep2"`, `--results-dir`와 같은 위치 기준이 아니라 명령의 작업 폴더 기준 상대 경로), `rotation: str`(`"on"`/`"off"`)
   - `@dataclass(frozen=True) class PosthocComparison`: `id: str`, `family: str`(`"primary"`/`"secondary"`), `a: Side`, `b: Side`, `description: str`
   - `POSTHOC_COMPARISONS`: Task 24 `docs/posthoc_plan.md` 비교 표의 11개, ID·무리·A·B 그대로. 차이는 A − B
   - 단계 번호는 config.PHASES와 대조하지 않는다 (단계 15·16은 아직 없음)
   - `analyze_posthoc(results_dir: Path, out_dir: Path, comparisons=POSTHOC_COMPARISONS, base_dir: Path = Path(".")) -> dict`
     - 각 쪽의 채점된 시도를 `analysis`의 기존 로더(채점 포함)로 읽어 job·combo·kv·scenarios로 거른다. 그 결과 폴더(`<results_dir>/<run_id>/<job>`)가 없거나 해당 시도가 없으면 그 비교는 `"status": "not run"`(시도 수 함께)
     - 회전 확인: 그 결과 폴더의 `job_meta.json` `env_vars`에서 `LLAMA_ATTN_ROT_DISABLE`이 `0`이 아닌 값이면 `"off"`, 없거나 `0`이면 `"on"`. 기대와 다르면 그 비교는 `"status": "error"`, `"detail": "rotation mismatch ..."`
     - 짝짓기: (scenario, length, depth_idx, rep)로. 두 쪽의 과제가 다른 폴더나 다른 run이면, 그 시나리오 과제 파일의 sha256(각 결과 폴더 `job_meta.json`의 과제 기록, 없으면 manifest)이 같아야 한다. 다르면 `"status": "error"`, `"detail": "task files differ ..."`
     - 검정: 등록 확증 검정과 같은 함수(칸 25개 정확 부호 뒤집기 `sign_flip_p`, 칸 부트스트랩 `slot_bootstrap_ci`, 10,000회, seed 20261208)를 쓴다. 출력: 쌍 수, b·c(A만 맞음·B만 맞음), A·B 성공률, 차이와 95% 구간, p
     - Holm: `family == "primary"`이고 `status == "ok"`인 비교들에만, α 0.05. 보조는 `holm_p` 없음
     - f16 회전 무관 확인: `<results_dir>/run_rot/dry_run`과 `<results_dir>/run1/dry_run`의 C1 f16-f16 답을 trial 키로 맞대어 출력이 같은 개수/전체 (`"f16_rotation_check"`; 폴더가 없으면 `"not run"`)
     - 쓰는 파일: `summary.json`(비교 전부, Holm, f16 확인, 만든 시각, 저장소 커밋), `comparisons.csv`, 비교에 나오는 조건마다 `success_by_length.csv`(run_id, job, combo, kv, scenario, length, k, n, rate)
   - CLI `analyze-posthoc [--results-dir results] [--out analysis/posthoc]`: 비교마다 한 줄 요약 출력 (ID, 상태, 차이 [구간], p, Holm p). 오류 상태가 하나라도 있으면 종료 코드 1, 아니면 0 ("not run"은 오류 아님)
2. 테스트 (`tests/test_posthoc.py`, 작은 가짜 결과 폴더와 과제로): 11개 ID와 무리, 짝짓기와 b·c 계산, 회전 불일치 거부, 과제 sha256 불일치 거부, "not run", Holm이 주 비교에만, f16 확인 개수, CLI 종료 코드
3. `docs/runbook.md`에 "14단계: 사후 탐색 (docs/posthoc_plan.md)" 추가 — 1차 서버 순서:
   - `git pull`, `python -m pytest -q`, `git log -1 --oneline`
   - 재확인 과제: `python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261209 --doc-shift 1 --tasks-dir tasks_rep2 --gpus 0,1` → 출력 sha256 앞 16자리를 표의 집 값과 비교 (값은 집 확인 뒤 채움: `<집 값>` 자리표시)
   - 창 A (쌍 A, 회전 켬): `echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"`가 `unset`인지 확인 → `python -m memcliff run --phases 11,10 --gpus 0,1 --port 8090 --run-id run_post 2>&1 | tee -ai results/console_post_A.log`
   - 창 B (쌍 B, 회전 끔): `export LLAMA_ATTN_ROT_DISABLE=1` → `echo`로 `1` 확인 → `python -m memcliff dry-run --gpus 2,3 --run-id run_rot` → `python -m memcliff run --phases 13,14 --gpus 2,3 --port 8091 --run-id run_rot 2>&1 | tee -ai results/console_rot_B.log` → 끝나면 `unset LLAMA_ATTN_ROT_DISABLE` → `echo`로 `unset` 확인 → `python -m memcliff run --phases 12 --gpus 2,3 --port 8091 --run-id run_rep2 --tasks-dir tasks_rep2 2>&1 | tee -ai results/console_rep2_B.log`
   - 어림 시간 (쌍 A 약 10시간, 쌍 B 약 9 + 6.6시간), 확인할 것(요약표 `ok`, `ctx 131072`), 그리고 끝나면 `python -m memcliff bundle`을 결과 폴더마다 (`--run-id run_post`, `run_rot`, `run_rep2`; 지원 여부를 확인해 맞는 명령으로 적는다) → 집으로
   - 2차 (S7, 단계 15·16)는 Task 27 뒤에 이어 쓴다는 한 줄

**커밋:** `feat: analyze-posthoc for the post-hoc comparisons; runbook step 14`


### Task 27: S7 다중 키 시나리오 — 과제 생성, 채점, 단계 15·16

**Files:** `memcliff/config.py`, `memcliff/needles.py` 또는 `memcliff/special_docs.py`, `memcliff/tasks.py`, `memcliff/scoring.py`, (필요하면 `memcliff/cli.py`), 테스트 (`tests/test_needles.py`, `tests/test_special_docs.py`, `tests/test_tasks.py`, `tests/test_scoring.py`, `tests/test_config.py`)

**배경:** 사후 탐색 5 (`docs/posthoc_plan.md`의 S7 정의, 비교 `llama_q4_vs_f16_S7`, `gemma_q4_vs_f16_S7`). "사후 탐색 공통 제약"이 그대로 적용된다. S4(닮은꼴) 코드에 이미 방해 문장 삽입(`build_lookalike_document`), `Task.distractors`, 채점의 `matched_distractor`가 있으니 그 틀을 따른다.

**S7 정의 (값 고정):**
1. 목표 바늘: S2와 같은 문장 틀(`<area> <room>` 장소 키, 7자리 숫자 값)의 바늘 1개. 키와 값은 S2와 같은 방식으로 `seed`, `Scenario.S7`, 칸(depth_idx, rep)에서 정한다 (S2 바늘과는 다른 값이 나오도록 시나리오 값이 난수 문자열에 들어감). 질문도 S2 틀
2. 방해 바늘 7개: 같은 문장 틀, 키는 목표 키와 서로 모두 다른 `<area> <room>` 조합, 값은 목표 값과 서로 모두 다른 7자리 숫자이며 목표 값과 앞 3자리도 겹치지 않음 (닮은꼴 S4와 구분: 값이 비슷하지 않음). 결정적(같은 seed·칸이면 같음)
3. 위치: 문서 본문을 8개 격자 위치 `k/7` (k = 0..7)로 본다. 목표는 그 칸의 깊이(`DEPTHS[depth_idx]`)에, 방해 7개는 목표 깊이에서 가장 가까운 격자점(같은 거리면 작은 k)을 뺀 나머지 7개 격자점에 넣는다. 문장 경계에 넣는 방식은 기존 바늘과 같게
4. 문서 길이: 프롬프트 토큰 수가 다른 시나리오와 같은 허용 범위(±16)에 들어야 한다. 바탕 글은 S1~S4처럼 에세이, 시작 소스는 `slot_start(...) + doc_shift` (Task 25 규칙 그대로)
5. `Task.distractors`에 방해 값 7개를 담는다
6. 채점: 값 추출은 S2와 똑같이 (첫 7자리 숫자 덩어리). `matched_distractor`는 S4와 S7에서: 정답이 아니고 추출 값이 방해 값 중 하나와 같으면 True. S1~S6 채점 결과는 바뀌지 않는다
7. 길이 8 × 위치 5 × 반복 5 = 200과제/모델

**내용:**
1. `config.py`: `Scenario.S7 = "S7"`(주석: 다중 키). `PHASES`에 `Phase(15, "C1", F16_Q4_KVS, (Scenario.S7,))` (사후 5, `run_post`), `Phase(16, "C3", F16_Q4_KVS, (Scenario.S7,))` (사후 5, `run_post`), `POSTHOC_PHASES`에 15·16 추가
2. 생성: 위 정의대로 S7 바늘·방해 바늘·문서 생성과 `build_tasks`의 S7 분기. `gen-tasks --scenarios S7`이 기존 과제 폴더에 S7 파일만 **추가**하고, 기존 시나리오 파일은 바이트 그대로 둔다 (manifest에 S7 항목이 더해짐)
3. 채점: 위 6
4. 테스트: 목표·방해 키 8개 모두 다름, 방해 값 7개가 목표 값·서로와 다르고 앞 3자리가 목표와 다름, 위치 규칙(깊이 5개 각각의 방해 격자점 집합), 결정성, 문서 안에 8개 문장이 모두 한 번씩 정해진 순서로 있음, 프롬프트 길이 ±16(가짜 토크나이저), 채점(정답, 방해 값을 답함 → `matched_distractor`, 엉뚱한 값, 거절), Task 25의 고정 sha256과 S1~S6 기본 출력 불변, 단계 표(16행, 사후 단계 시도 수 15: 400, 16: 400, 사후 합 2,800, 등록 합 5,800 그대로)
5. 확인해서 보고할 것 (명명된 위험): (a) 결과 폴더의 `job_meta.json` 과제 기록이 그 단계의 시나리오 파일만 담는지 — S7 파일을 `tasks/`에 더해도 이미 시작한 단계 1~14 폴더의 이어서 실행이 거부되지 않아야 한다. (b) 등록 `analyze`가 run1에 대해 바뀌지 않는지 — 집에 있는 run1 사본(`/root/memcliff-server/work3/results`, 과제 `/root/memcliff-server/work3/tasks`)으로 고치기 전과 후에 `analyze`를 돌려 `summary.json`과 CSV가 같은지(만든 시각·커밋 필드 제외) 비교해 보고에 적는다

**커밋:** `feat: S7 multi-key scenario (target + 7 distractors), scoring, phases 15-16`

### Task 28: 사후 비교의 방해 값 집계, 실행 순서서 14단계 2차

**Files:** `memcliff/posthoc.py`, `docs/runbook.md`, `docs/posthoc_plan.md`, `tests/test_posthoc.py`

**내용:**
1. `analyze-posthoc`의 조건별 `success_by_length.csv`에 `n_matched_distractor` 열(그 길이에서 방해 값을 답한 시도 수, S7·S4가 아니면 0)과, `summary.json`의 각 비교 양쪽에 `n_matched_distractor` 합계를 더한다. 검정과 Holm은 바꾸지 않는다
2. `docs/posthoc_plan.md`: S7 위치 규칙(격자 `k/7`, 목표에 가장 가까운 점 제외)과 방해 값 규칙(앞 3자리 다름)을 한 문단으로 고정하고, "자세한 위치 규칙은 Task 27" 문구를 바꾼다
3. `docs/runbook.md` 14단계 끝에 "2차 (S7, 단계 15·16)" 절: 1차가 다 끝나고 집에서 "진행"을 받은 뒤 `git pull`(한 줄씩, 토큰 입력), `python -m pytest -q`, 과제 만들기 `python -m memcliff gen-tasks --model-id llama31-8b-q4km --scenarios S7 --gpus 0,1`, `python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S7 --gpus 0,1` (출력 sha256 앞 16자리를 표의 집 값과 비교, 값은 `<집 값 Llama S7>`, `<집 값 Gemma S7>` 자리표시 — 집 확인 뒤 채움), 회전 변수가 없는지 `echo` 확인, 창 A `run --phases 16 --gpus 0,1 --port 8090 --run-id run_post` (Gemma, 약 6.6시간), 창 B `run --phases 15 --gpus 2,3 --port 8091 --run-id run_post` (Llama, 약 2.8시간), 끝나면 `bundle --run-id run_post` → 집. 명령마다 한 줄씩 붙여 넣으라는 한 문장
4. 테스트: 열·합계, 실행 순서서 2차 절의 명령이 실제 옵션으로 파싱되는지(기존 `test_runbook_step_14` 방식)

**커밋:** `feat: analyze-posthoc distractor counts; runbook step 14 batch 2 (S7)`


---

## 확인 도우미 (2026-11-20, `docs/verifier_plan.md`)

긴 문서 + 작은 GPU + KV 압축에서 의심스러운 답을 알려 주고, 경고 뒤 할 일을 안내하는 도구와 그 평가·시연. 판정 기준(확신도 0.79 이하, 세 단계, 미리 정한 판정)은 `docs/verifier_plan.md`에 사후 데이터를 보기 전에 고정했다(커밋 `83fd2c8`). 이 기준을 바꾸지 않는다.

**확인 도우미 공통 제약 (Task 29~31):**
- "사후 탐색 공통 제약"(Task 24 위)이 그대로 적용된다: 등록 실험·`analyze` 출력 불변, `docs/preregistration.md`·`docs/posthoc_plan.md`·`docs/verifier_plan.md`의 기준 불변, 커밋은 사용자 이름으로만(`Co-Authored-By`·Claude 줄 없음), 전체 테스트 `.venv/bin/python -m pytest -q -W error` 통과, 문서·화면 글은 한국어로 짧고 평이하게
- 확신도 = 생성된 모든 토큰의 (1위 확률 − 2위 확률) 평균 (`analysis._margins`의 세 번째 값). 기준 `CONF_THRESHOLD = 0.79`
- 경고 = 1단계(문자열 확인: 글자 그대로 답하는 질문에서 채점과 같은 방식으로 뽑은 값이 문서에 없음) 또는 2단계(확신도 ≤ 0.79). 3단계(run1에서 잰 믿을 수 있는 길이 초과)는 표시만, 경고에 넣지 않음. 거절은 따로
- 경고 뒤 안내 순서: (1) 근거 줄 보기 (2) 문서를 나눠 다시 묻기 (3) 메모리가 되면 압축을 낮춰 다시 묻기 (효과가 작다는 등록 데이터 수치와 함께) — "같은 설정으로 다시 묻기"는 안내하지 않음 (출력이 같음)

### Task 29: 확인 모듈 `memcliff/verify.py`와 `analyze-verify`

**Files:** `memcliff/verify.py`(새로), `memcliff/data/reliable_lengths.json`(새로), `memcliff/cli.py`, `tests/test_verify.py`(새로)

**내용:**
1. `verify.py`
   - `CONF_THRESHOLD = 0.79`, `confidence(top2) -> float | None` (`analysis._margins`의 세 번째 값을 그대로 쓴다)
   - `evidence_lines(document: str, value: str, max_lines: int = 5, context: int = 1) -> list[dict]`: 값이 들어 있는 줄(대소문자 무시)을 줄 번호와 앞뒤 `context`줄과 함께, 최대 `max_lines`개
   - `check(*, scenario: str, document: str, output: str, top2, doc_tokens: int, combo: str | None, kv: str | None, reliable: dict | None) -> dict`: 채점 모듈의 추출로 값을 뽑고, `refusal`, `extracted`, `absent`(1단계, 글자 그대로 답하는 시나리오 S2·S3·S3c·S6·S7에서만), `confidence`, `low_confidence`(2단계), `reliable_length`·`over_reliable`(3단계, 표에 있을 때만), `warn`(1 또는 2단계), `evidence`(값이 있을 때 `evidence_lines`)을 돌려준다
   - `memcliff/data/reliable_lengths.json`: run1 `summary.json`의 `reliable_lengths`(성공률 90%)에서 (combo, kv, scenario) → 길이·구간. 집 사본 `/root/memcliff-server/work3/analysis/run1/summary.json`에서 만드는 함수 `build_reliable_table(summary: dict) -> dict`와 그 출력 파일을 함께 커밋
2. `analyze-verify` 명령: `python -m memcliff analyze-verify [--results-dir results] [--run run_post=tasks --run run_rot=tasks --run run_rep2=tasks_rep2] [--reference run1=tasks] [--out analysis/verify]`
   - 각 run의 유효 시도를 `analysis`의 기존 로더(채점 포함)로 읽고 `check`를 적용
   - `docs/verifier_plan.md`의 지표를 그대로: 경고 비율, 거절이 아닌 오답의 재현율, 정밀도, 오탐률 (칸 단위 부트스트랩 95% 구간, 10,000회, seed 20261208), 확신도 AUC(동점 1/2), 같은 경고 비율의 길이 규칙(가장 긴 문서부터) 재현율, 미리 정한 두 판정. 전체·run별·모델별
   - `--reference`(run1)는 "기준을 정한 데이터"로 따로 표시해 함께 낸다
   - 출력: `summary.json`, `metrics.csv`, 콘솔 요약
3. 테스트: `confidence`가 `_margins`와 같음, `evidence_lines`, `check`의 단계별 판정(문서에 없는 값, 낮은 확신도, 거절, 문장 질문은 1단계 없음, 표에 없는 조합은 3단계 없음), 지표 계산(작은 가짜 데이터로 손계산과 일치), 판정 규칙, 길이 규칙 비교

**커밋:** `feat: verify module (three checks) and analyze-verify`

### Task 30: `ask` 명령 — 질문 하나에 답·확인·안내, 나눠 다시 묻기

**Files:** `memcliff/ask.py`(새로), `memcliff/cli.py`, `tests/test_ask.py`(새로)

**내용:**
1. `python -m memcliff ask --doc FILE --question TEXT --kind number|hash|ip|text [--model-id ID --kv K-V --gpus ... --port N | --url URL] [--split] [--json]`
   - 서버: `--url`이 있으면 떠 있는 llama-server를 쓰고, 없으면 실험 명령과 같은 방식(`LlamaServer`, ctx 131,072, 같은 KV 설정)으로 띄우고 끝나면 끈다
   - 프롬프트와 요청은 실험과 같은 형식(문서 + 질문 감싸기, `n_probs = 2`, 같은 생성 설정)을 재사용한다. `--kind`는 채점 추출에 쓸 시나리오로 대응(number→S2, hash→S3, ip→S6, text→S1)
   - 출력: 답, 뽑은 값, 확신도(0~1과 막대), 세 단계 결과, 근거 줄. 경고면 안내 순서 (1)~(3)을 문장으로. (3)에는 "등록 실험에서 압축을 끄면 오답의 24~32%만 고쳐졌다"를 덧붙인다
2. `--split`: 문서를 줄 경계로 나눠 조각마다 토큰 수 ≤ 30,720(질문 포함 32K 안), 앞 조각과 512토큰 이상 겹치게 만든다(토큰 수는 서버 `/tokenize`). 조각마다 같은 질문 → 조각별 답과 확신도. 묶음 판정: 거절이 아닌 답이 하나 이상이고 정규화 후 모두 같으면 "일치", 모두 거절이면 "답 없음", 다르면 "갈림 — 사람 확인 필요"(답을 확신도 순으로). 출력에 "답이 없는 조각에서 모델이 지어낸 답을 낼 수 있다(아직 측정 안 함)"를 한 줄 표시
3. `--json`: 위 내용을 JSON으로
4. 테스트: 기존 테스트의 가짜 서버 방식으로 — 요청 형식, 확인 결과 연결, 안내 문구, 조각 나누기(토큰 상한, 겹침, 줄 경계), 묶음 판정 세 경우, `--url` 사용 시 서버를 띄우지 않음

**커밋:** `feat: ask command with checks, evidence lines and split re-ask`

### Task 31: 시연 페이지 (인터넷 없이 열림)

**Files:** `memcliff/demo_export.py`(새로), `memcliff/cli.py`, `demo/index.html`, `demo/app.js`, `demo/style.css`(새로), `tests/test_demo_export.py`(새로)

**내용:**
1. `python -m memcliff export-demo [--results-dir results] [--run run1=tasks ...] [--out demo/data.js]`
   - 시도 고르기: 각 (combo, kv, scenario)에서 오답 전부 + 맞은 답 길이별 2개(결정적으로 고름)
   - 시도마다: 질문, 정답, 모델 출력, 뽑은 값, 정오, 확신도, `check` 결과(세 단계·경고), 근거 줄, 문서 발췌(바늘 문장 앞뒤 약 600자와 근거 줄 앞뒤 — 문서 전체는 넣지 않음), 같은 과제의 f16 결과, 같은 바늘·위치·반복의 32K 문서 결과("짧은 문서였다면"으로 표시)
   - 모델·압축별 두 길이(들어가는 길이: run1 `fit_lengths` 12 GiB / 믿을 수 있는 길이: `reliable_lengths`)와 경고 지표 요약(`analyze-verify` 결과가 있으면 그 값, 없으면 run1 기준 값으로 "기준 데이터" 표시)
   - `window.DEMO_DATA = {...}` 형태의 JS 파일 하나(브라우저가 파일로 열어도 읽히게), 10 MB 이하, 같은 입력이면 같은 출력
2. `demo/index.html`·`app.js`·`style.css`: 외부 라이브러리·CDN 없이 순수 HTML/CSS/JS, 한국어 화면
   - **둘러보기**: 모델·압축·질문 종류·길이·정오·경고 여부로 거르기 → 목록 → 고르면: 질문, 답, 정답 여부, 확신도 게이지(0.79 선 표시), 세 단계 배지, 근거 줄, 문서 발췌, 경고 뒤 안내 순서
   - **같은 질문, 다른 설정**: 같은 과제의 압축 조건별 답과 f16, "짧은 문서였다면" 답을 나란히
   - **두 길이**: 모델·압축별 들어가는 길이와 믿을 수 있는 길이(구간) 막대
   - **경고 성적**: 재현율·경고 비율·길이 규칙 비교 표 (데이터 출처 표시: 기준 데이터 / 사후 데이터)
   - 화면 폭 360px에서도 읽히게, 색만으로 구분하지 않게(배지에 글자)
3. 테스트: 내보내기 결정성, 크기 상한, 스키마(페이지가 쓰는 키가 다 있음), 고르기 규칙

**커밋:** `feat: offline demo page and export-demo`


---

## 3차 사후 탐색 (2026-11-21, 사후 탐색 1·2차 결과를 본 뒤)

1·2차 결과(`docs/posthoc_plan.md`)를 본 뒤 정한 **탐색 실험**이다. 목적: (1) Gemma 3 12B의 4비트 문장 손해가 독립 과제 세트에서 재현되는지 한 번에 판정, (2) 모델을 늘려 "계열 × 크기" 2×2(Llama 8B/3B, Gemma 12B/4B)로 압축 효과와 방해 바늘 하락을 본다. "사후 탐색 공통 제약"(Task 24 위)이 그대로 적용되고, 다음이 더해진다:
- 확인 도우미(`memcliff/verify.py`, `docs/verifier_plan.md`, 태그 `verifier-frozen`)의 시험 데이터 목록과 판정은 **바뀌면 안 된다** (단계 10~16, run_post·run_rot·run_rep2)
- 1·2차 사후 비교 11개(`POSTHOC_COMPARISONS`)와 그 Holm 무리(9개)는 그대로 둔다. 3차는 **별도 무리**
- 새 모델: C4 = Gemma 3 4B IT Q4_K_M (`gemma3-4b-q4km`, 파일 `gemma-3-4b-it-Q4_K_M.gguf`, 2,489,757,856 B, https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf), C5 = Llama 3.2 3B Instruct Q4_K_M (`llama32-3b-q4km`, 파일 `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, 2,019,377,696 B, https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf)
- 재확인 과제 세트: `tasks_rep3` (seed 20261210, doc_shift 2), `tasks_rep4` (seed 20261211, doc_shift 3). 기존 `tasks_rep2` (20261209, 1)는 그대로
- run-id: 새 모델 `run_post3`, 재확인 `run_rep3`, `run_rep4`

### Task 32: 3차 사후 단계 17~20, 새 모델 C4·C5, 재확인 세트 일반화

**Files:** `memcliff/config.py`, `memcliff/cli.py`, `memcliff/verify.py`(값은 그대로, 필요하면 참조만 바꿈), `docs/posthoc_plan.md`, 테스트

**내용:**
1. `COMBOS`에 C4, C5 (위 값, 계열 문자열은 기존과 같은 방식: `"gemma"`, `"llama"`)
2. `PHASES`에 추가 (모두 회전 켬):
   - `Phase(17, "C4", F16_Q4_KVS, (Scenario.S1, Scenario.S7))` — 3차, `run_post3`
   - `Phase(18, "C5", F16_Q4_KVS, (Scenario.S1, Scenario.S7))` — 3차, `run_post3`
   - `Phase(19, "C3", F16_Q4_KVS, (Scenario.S1,))` — 3차 재확인, `tasks_rep3`, `run_rep3`
   - `Phase(20, "C3", F16_Q4_KVS, (Scenario.S1,))` — 3차 재확인, `tasks_rep4`, `run_rep4`
   `POSTHOC_PHASES`에 17~20을 더한다 (run1 거부·회전 확인이 그대로 적용)
3. 재확인 세트를 단계별로: 단계 → (과제 폴더, seed, doc_shift) 대응표 `REPLICATION_SETS = {12: ("tasks_rep2", 20261209, 1), 19: ("tasks_rep3", 20261210, 2), 20: ("tasks_rep4", 20261211, 3)}`. `run`의 과제 세트 확인(`_task_set_problem`)은 그 단계의 seed·doc_shift와 manifest가 정확히 같아야 시작하고, 거부 문구는 맞는 `--tasks-dir`를 말한다. 그 밖의 단계는 지금처럼 기본 과제만
4. **확인 도우미 불변**: `verify.PLANNED_JOBS`가 지금과 똑같은 값(run_post: phase10·11·15·16, run_rot: phase13·14, run_rep2: phase12)이어야 한다. 1·2차 단계를 따로 묶는 상수(예: `POSTHOC_BATCH12_PHASES = (10, …, 16)`)를 두고 verify가 그것을 쓰게 하는 정도만 허용. `REPLICATION_PHASES`·`REPLICATION_TASKS_DIR` 등 기존 이름을 verify나 테스트가 쓰면 값과 의미를 지킨다. 테스트로 `PLANNED_JOBS`를 고정
5. `_combo_kvs`: 등록 단계가 없는 조합(C4, C5)은 그 조합의 사후 단계 KV를 쓴다 → `dry-run --combo C4|C5`, `memory-curve --combo C4|C5`가 f16-f16, q4_0-q4_0 두 조건. C1~C3은 지금과 같음
6. dry-run: 등록 단계가 없는 조합은 그 조합 단계의 시나리오(S1, S7) × 길이 2K·8K × 깊이 0.5 × 반복 0으로 돈다 (S2·S3 과제가 없으므로). C1~C3 dry-run은 그대로
7. `docs/posthoc_plan.md`에 "3차 사후 탐색 (2026-11-21)" 절 (한국어): 목적, 실험 표(단계, 모델, 과제 폴더, run-id), 비교 목록(아래 ID 그대로, Task 33이 사용), 검정(등록과 같은 방법, 3차 주 비교 5개에 별도 Holm α 0.05), 읽기 규칙, 메모리 곡선(C4·C5, GPU 한 장)
   - 주 비교 (A − B):

     | ID | A | B |
     | --- | --- | --- |
     | `gemma_q4_vs_f16_S1_rep_pooled` | C3 q4_0-q4_0 S1, 세 재확인 세트 (run_rep2/phase12 tasks_rep2, run_rep3/phase19 tasks_rep3, run_rep4/phase20 tasks_rep4) | 같은 세 세트의 C3 f16-f16 S1 |
     | `gemma4b_q4_vs_f16_S1` | run_post3/phase17 C4 q4_0-q4_0 S1 | 같은 단계 C4 f16-f16 S1 |
     | `gemma4b_q4_vs_f16_S7` | run_post3/phase17 C4 q4_0-q4_0 S7 | 같은 단계 C4 f16-f16 S7 |
     | `llama3b_q4_vs_f16_S1` | run_post3/phase18 C5 q4_0-q4_0 S1 | 같은 단계 C5 f16-f16 S1 |
     | `llama3b_q4_vs_f16_S7` | run_post3/phase18 C5 q4_0-q4_0 S7 | 같은 단계 C5 f16-f16 S7 |

   - 합친 비교의 칸: 세트 × 깊이 × 반복 = 75칸, 칸 안에서 세트별로 짝지은 차이의 합. 원래 과제(가설을 만든 세트)는 넣지 않는다. tasks_rep2 결과(−3.0%p)는 이미 본 것임을 문서에 밝힌다
   - 보조 (기술, 보정 없음): `gemma_q4_vs_f16_S1_rep3`, `gemma_q4_vs_f16_S1_rep4` (세트별)
   - 읽기 규칙: (1) 합친 비교가 4비트 < f16이고 3차 Holm p < 0.05이면 "Gemma 12B의 4비트 문장 손해가 독립 세트에서 재현됨(사후)", 아니면 "재현되지 않음 / 작음"으로 구간과 함께. (2) 새 모델은 모델별 비교만, 하위 분석을 덧붙이지 않음. (3) 압축과 무관한 길이 하락(S7 f16 곡선)은 기술 통계로만
8. 테스트: 단계 표(20행, 사후 시도 수 17: 800, 18: 800, 19: 400, 20: 400), C4·C5, 재확인 대응표와 거부(19를 tasks_rep2로, 20을 tasks로 등), `PLANNED_JOBS` 고정, `_combo_kvs("C4")`, C4 dry-run 조건·시나리오, 기본 과제 바이트 고정 테스트 통과

**커밋:** `feat: post-hoc batch 3 (phases 17-20, combos C4/C5, replication sets rep3/rep4)`

### Task 33: 합친 재확인 비교와 3차 무리, 사후 메모리 곡선의 들어가는 길이

**Files:** `memcliff/posthoc.py`, `memcliff/cli.py`(필요하면), `tests/test_posthoc.py`

**내용:**
1. 3차 비교 목록 `POSTHOC_BATCH3_COMPARISONS` (Task 32 문서의 ID·쪽 그대로, 주 5 + 보조 2). 여러 세트를 합치는 쪽을 표현할 수 있게 (예: 한 비교가 (A쪽, B쪽) 짝 여러 개를 가짐). 짝마다 지금처럼 과제·회전·빌드 확인을 하고, 칸 키에 세트를 넣어 75칸으로 `analysis`의 같은 검정 함수(부호 뒤집기, 칸 부트스트랩)를 쓴다
2. `analyze-posthoc`가 1·2차 무리(지금 그대로, 출력 불변)와 3차 무리를 함께 낸다: `summary.json`에 무리별 Holm·interim, 콘솔에 무리별 표. 1·2차 출력의 기존 키와 값은 바뀌지 않는다 (테스트로 확인)
3. 사후 run의 메모리 곡선(`results/<run-id>/memory/<조합>.jsonl`, 예: run_post3의 C4·C5)이 있으면, 등록 분석과 같은 함수로 8·12·16 GiB에 들어가는 문서 길이(여유 1 GiB, 외삽 표시)를 계산해 `summary.json`과 콘솔에 낸다
4. 테스트: 75칸 합산이 세트별 칸 합과 맞는지, 세트 하나가 없으면 그 비교는 not run, 무리별 Holm, 1·2차 출력 불변, 메모리 곡선 들어가는 길이

**커밋:** `feat: analyze-posthoc batch 3 (pooled replication, model comparisons, fit lengths)`

### Task 34: 실행 순서서 15단계 (3차 사후 탐색)

**Files:** `docs/runbook.md`, `tests/test_posthoc.py`(또는 실행 순서서 테스트가 있는 곳)

**내용:** 15단계 절 (한국어, 한 줄씩 붙여 넣으라는 문장 포함): 준비(`git pull`, `git log`, `pytest`), 모델 받기(위 URL 두 개, `curl -fL --retry 3 -O`, 크기 확인), 과제 만들기 4줄 — `gen-tasks --model-id gemma3-4b-q4km --scenarios S1,S7 --gpus 0,1`, `gen-tasks --model-id llama32-3b-q4km --scenarios S1,S7 --gpus 0,1`, `gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261210 --doc-shift 2 --tasks-dir tasks_rep3 --gpus 0,1`, `gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261211 --doc-shift 3 --tasks-dir tasks_rep4 --gpus 0,1` (sha256 자리표시 `<집 값 …>` — 집 확인 뒤 채움. Llama 3.2 프롬프트에 생성 날짜가 들어가므로 집도 같은 날 만든다는 주의), 짧은 시험(`dry-run --combo C4 --gpus 2,3 --port 8091 --run-id run_post3`, `--combo C5` 같게, `ok`·`fallback no` 확인), 두 쌍 동시에 (창 A, 차례로: `run --phases 19 --gpus 0,1 --port 8090 --run-id run_rep3 --tasks-dir tasks_rep3` 끝나면 `run --phases 20 --gpus 0,1 --port 8090 --run-id run_rep4 --tasks-dir tasks_rep4`; 창 B: `run --phases 17,18 --gpus 2,3 --port 8091 --run-id run_post3`), 회전 변수 `echo` 확인, 창 B가 끝나면 GPU 2·3에서 메모리 곡선 `memory-curve --combo C4 --gpu 2 --port 8092 --run-id run_post3`, `--combo C5 --gpu 3 --port 8093 --run-id run_post3`, 끝나면 `bundle --run-id run_post3|run_rep3|run_rep4` → 집 새 폴더(`E:\memcliff-results\batch3`). 어림 시간. 명령마다 실제 옵션으로 파싱되는지 테스트

**커밋:** `docs: runbook step 15 (post-hoc batch 3)`


---

## 4차 사후 탐색 (2026-11-23, 1~3차와 재분석을 본 뒤)

`docs/posthoc_plan.md`의 "4차 사후 탐색 (2026-11-23)" 절(커밋 `9a46587`, 실행 전에 고정)이 실험·비교·읽기 규칙의 기준이다. "사후 탐색 공통 제약"(Task 24 위)과 3차의 추가 제약이 그대로 적용되고, 다음이 더해진다:
- **이미 있는 자료와 출력은 바뀌면 안 된다**: 기본 과제(S1~S7)와 재확인 세트의 바이트 고정 테스트, 등록 `analyze`(run1), 사후 1·2차와 3차의 비교 목록·Holm 무리·출력 키, `verify.PLANNED_JOBS`, `scripts/make_figures.py`와 `scripts/reanalyze.py`의 결과
- 새 시나리오 `S7h`, 새 조합 C6, 단계 21~24, run-id `run_post4`(회전 켬), `run_rot4`(단계 24, 회전 끔)
- C6 = Qwen2.5-7B-Instruct Q4_K_M (`qwen25-7b-q4km`, 계열 `"qwen"`, 파일 `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, 4,683,074,240 B, sha256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`, https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf)

### Task 35: S7h 해시 값 시나리오, 단계 21·22

**Files:** `memcliff/config.py`, `memcliff/needles.py`, `memcliff/special_docs.py`, `memcliff/tasks.py`, `memcliff/scoring.py`, `memcliff/posthoc.py`(`DISTRACTOR_SCENARIOS`만), (필요하면 `memcliff/cli.py`), 테스트

**S7h 정의 (값 고정):**
1. `Scenario.S7H = "S7h"`. 같은 칸(seed, depth_idx, rep, 길이, doc_shift)의 S7과 **목표 키, 방해 키 7개와 그 순서, 방해 깊이, 에세이 시작점이 모두 같다.** 값만 다르다. S7의 기존 코드 경로와 난수 문자열은 바꾸지 않는다(S7 과제 바이트 고정). 방법의 예: S7 목표 바늘과 S7 방해 키를 지금 함수로 만든 뒤, 값만 S7h용 난수(`seed`, `"S7h"`, 칸)로 새로 뽑아 바꾼다
2. 값: 소문자 32자리 16진수(`getrandbits(128):032x`와 같은 꼴). 방해 값 7개는 목표 값·서로와 다르고, 앞 3글자가 목표 값의 앞 3글자와 다르다
3. 문장과 질문은 S7과 같다: "The access code for the {key} is {value}." / "What is the access code for the {key}?"
4. 문서 길이: 프롬프트 토큰 수가 다른 시나리오와 같은 허용 범위(±16). 방해 값 7개를 `Task.distractors`에
5. 채점: 값 추출은 S3과 같다(32자리 16진수, 없으면 8자리 이상 가장 긴 16진수, 소문자 비교). `char_match`도 S3처럼. `matched_distractor`는 S4·S7·S7h에서. S1~S7 채점 결과는 바뀌지 않는다
6. 길이 8 × 위치 5 × 반복 5 = 200과제/모델

**내용:**
1. `config.py`: `Scenario.S7H`, `Phase(21, "C3", F16_Q4_KVS, (Scenario.S7H,))`, `Phase(22, "C5", F16_Q4_KVS, (Scenario.S7H,))` (4차, `run_post4`), `POSTHOC_PHASES`에 21·22. `POSTHOC_BATCH12_PHASES`는 그대로
2. 생성과 `build_tasks`의 S7h 분기, `gen-tasks --scenarios S7h`가 기존 과제 폴더에 S7h 파일만 더한다(기존 파일 바이트 그대로, manifest에 항목 추가)
3. `posthoc.DISTRACTOR_SCENARIOS`에 `"S7h"`
4. 테스트: 같은 칸의 S7과 S7h가 키 8개·키 순서·방해 깊이·에세이 시작이 같고 값만 다름(가짜 토크나이저로 문서에서 문장 8개를 찾아 대조), 값 규칙(32자리, 서로 다름, 앞 3글자), 결정성, 프롬프트 ±16, 채점(정답, 대문자로 답함, 방해 값 → `matched_distractor`, 엉뚱한 해시, 일부만 베낌의 `char_match`, 거절), 기존 바이트 고정 테스트 통과, 단계 표(22행, 사후 시도 수 21: 400, 22: 400)
5. 확인해서 보고할 것: (a) S7h를 `tasks/`에 더해도 이미 끝난 결과 폴더(run_post 등)의 `job_meta` 과제 기록과 이어서 실행 검사가 영향받지 않는지, (b) `scripts/reanalyze.py`·`scripts/make_figures.py`·`analyze-verify`가 S7h 파일이 있는 폴더에서도 같은 결과를 내는지(그 스크립트들은 시나리오를 골라 읽는다)

**커밋:** `feat: S7h scenario (S7 with 32-hex values), scoring, phases 21-22`

### Task 36: 양성 대조군 C6 (Qwen2.5-7B), 단계별 길이, 단계 23·24

**Files:** `memcliff/config.py`, `memcliff/cli.py`, (필요하면 `memcliff/posthoc.py`), 테스트

**내용:**
1. `COMBOS`에 C6 (위 값)
2. `Phase`에 선택 필드 `lengths: tuple[int, ...] = LENGTHS`(기본값이면 지금과 같음). `QWEN_LENGTHS = (2048, 4096, 8192, 16384)`
3. `PHASES`에 `Phase(23, "C6", F16_Q4_KVS + K_V_ONLY_KVS, (Scenario.S2, Scenario.S7), QWEN_LENGTHS)` (회전 켬, `run_post4`), `Phase(24, "C6", Q4_KVS, (Scenario.S2, Scenario.S7), QWEN_LENGTHS)` (회전 끔, `run_rot4`). `POSTHOC_PHASES`에 23·24, `ROTATION_OFF_PHASES`에 24
4. 단계의 길이를 쓰는 곳: `run`의 칸 목록과 과제 완전성 확인(지금 `_cells(phase.scenarios, LENGTHS, …)`), 시도 수 표시, 그리고 단계의 길이에 맞춰야 하는 다른 확인. `gen-tasks --model-id qwen25-7b-q4km --scenarios S2,S7 --lengths 2048,4096,8192,16384`로 만든 과제로 단계 23·24가 돌아야 한다. 등록 단계와 1~3차 단계의 동작·문구는 그대로
5. 등록 단계가 없는 조합의 `dry-run`(Task 32의 규칙): C6은 단계 23의 시나리오 S2·S7 × 길이 2K·8K × 깊이 0.5 × 반복 0, KV는 `_combo_kvs("C6")` = 단계 23·24의 KV(f16-f16, q4_0-q4_0, q4_0-f16, f16-q4_0). 회전 끔 조건은 dry-run에서 따로 하지 않는다
6. `memory-curve --combo C6`은 이번에 쓰지 않는다. 막을 필요는 없지만, 쓰면 그 결과가 계획에 없다는 것만 문서화
7. 테스트: 단계 표(24행, 사후 시도 수 23: 800, 24: 200), C6, `Phase.lengths` 기본값, 단계 23 칸 목록(2과제 × 4길이 × 25), 16K까지만 만든 과제로 단계 23 시작 가능·전체 길이를 요구하지 않음, 24가 회전 끔 변수 없이는 거부, `_combo_kvs("C6")`, C6 dry-run 조건·시나리오, 기존 단계의 `run` 칸 목록 불변

**커밋:** `feat: positive control C6 (Qwen2.5-7B), per-phase lengths, phases 23-24`

### Task 37: 4차 비교 무리, 실행 순서서 17단계

**Files:** `memcliff/posthoc.py`, `docs/runbook.md`, `tests/test_posthoc.py`(또는 실행 순서서 테스트가 있는 곳)

**내용:**
1. `POSTHOC_BATCH4_COMPARISONS`: `docs/posthoc_plan.md` 4차 절의 ID·쪽 그대로 (주 6, 보조 2). Qwen 비교의 쪽은 S2+S7 합침, 길이는 단계 23·24의 4개. `qwen_q4_rotoff_vs_f16`과 `qwen_rotoff_vs_roton`의 A쪽은 `run_rot4` 단계 24(회전 끔 확인), B쪽은 `run_post4` 단계 23(회전 켬 확인)
2. `analyze-posthoc`가 1·2차, 3차, 4차 무리를 함께 낸다: 4차 Holm(주 6)·interim, `comparisons_batch4.csv`, `success_by_length_batch4.csv`(S7h 방해 값 수 포함), 콘솔 표. 1·2차와 3차 출력의 키와 값은 그대로(테스트)
3. `docs/runbook.md` 17단계 (한국어, 한 줄씩 붙여 넣으라는 문장, 서버에서): 준비(`git pull`, `git log -1`, `pytest`), C6 모델 받기(`cd ~/models`, 위 URL로 `curl -fL --retry 3 -O`, `ls -l` 크기 확인), `check --gpus 0,1 --run-id run_post4`, 과제 만들기 — `gen-tasks --model-id gemma3-12b-q4km --scenarios S7h --gpus 0,1`, `gen-tasks --model-id llama32-3b-q4km --scenarios S7h --gpus 0,1`(Llama 날짜 주의: `date`도 적기), `gen-tasks --model-id qwen25-7b-q4km --scenarios S2,S7 --lengths 2048,4096,8192,16384 --gpus 0,1` (sha256 자리표시 `<집 값 …>`), 짧은 시험 `dry-run --combo C6 --gpus 2,3 --port 8091 --run-id run_post4`, 창 A `run --phases 21 --gpus 0,1 --port 8090 --run-id run_post4`, 창 B `run --phases 22,23 --gpus 2,3 --port 8091 --run-id run_post4` 뒤 같은 창에서 `export LLAMA_ATTN_ROT_DISABLE=1`, 확인 `echo`, `run --phases 24 --gpus 2,3 --port 8091 --run-id run_rot4`, `unset`, 서버 로그에서 회전 끔 줄 확인, 끝나면 `bundle --run-id run_post4`, `bundle --run-id run_rot4` → 집 `E:\memcliff-results\batch4` (scp 2줄 + `scp -r cpsgpu:~/memory-cliff/tasks/llama32-3b-q4km .`), 집에서 묶음 풀기 줄. 어림 시간(쌍 A 6.5시간, 쌍 B 4시간). 기존 16단계(집, 확인 도우미)는 번호를 바꾸지 않는다
4. 테스트: 4차 비교의 쪽·짝 수(S7h 200, Qwen 200), 무리별 Holm, 회전 확인, 1~3차 출력 불변, 실행 순서서 17단계 명령이 실제 옵션으로 파싱되는지

**커밋:** `feat: analyze-posthoc batch 4; runbook step 17`


---

## 5차 사후 탐색 (2026-11-24, 4차 실행 중에 정함)

`docs/posthoc_plan.md`의 "5차 사후 탐색 (2026-11-23)" 절(커밋 `f5753aa`, 실행 전에 고정)이 실험·비교·읽기 규칙의 기준이다. "사후 탐색 공통 제약"(Task 24 위), 3차·4차의 추가 제약이 그대로 적용되고, 다음이 더해진다:
- **이미 있는 자료와 출력은 바뀌면 안 된다**: 기본 과제(S1~S7)·S7h·재확인 세트의 바이트 고정 테스트, 등록 `analyze`(run1), 사후 1·2차·3차·4차의 비교 목록·Holm 무리·출력 키와 값, `verify.PLANNED_JOBS`, `scripts/make_figures.py`와 `scripts/reanalyze.py`의 결과, C1·C3의 `dry-run`·`placement-check` 조건과 시나리오
- `TASKS_GENERATOR`는 그대로 2이다 (올리면 서버의 기존 과제 폴더가 모두 거부된다)
- 새 시나리오 `S8`, 단계 25~27, run-id `run_post5`(모두 회전 켬)
- 자료 EVTX-ATTACK-SAMPLES `evtx_data.csv`: `https://raw.githubusercontent.com/sbousseaden/EVTX-ATTACK-SAMPLES/ed4832530e363c153535100047db8e4b05546d3d/evtx_data.csv`, 4,262,506 B, sha256 `9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff`, GPL-3.0. 자료(`data/sysmon/`)와 그것으로 만든 과제 파일은 커밋하지 않는다(`.gitignore`의 `data/`, `tasks/`). 시험용 CSV는 **합성**으로 만든다
- 실제 자료가 있어야 하는 테스트는 `data/sysmon/evtx_data.csv`가 없으면 건너뛴다(`pytest.mark.skipif`). 구현할 때는 `scripts/fetch_data.sh sysmon`으로 받아 그 테스트도 돌린다

**검토 초점** (어느 과제의 기본 테스트로도 잘 안 잡히는 것, 해당 과제에 테스트를 넣는다):
1. 문서 가장자리의 아주 긴 줄(실제 자료 최대 약 5,800자): 통째로 빠져 문서가 짧아지지 않고 잘려서 들어간다 (Task 38)
2. 모델이 `Hashes` 값 전체(`SHA1=…,MD5=…,SHA256=…,IMPHASH=…`)나 `SHA256=` 붙은 꼴, 소문자로 답함: 정답 (Task 38)
3. 모델이 해시 앞 32자리만 답함: `partial`이지 `in_document`가 아니다 (Task 38)
4. 25칸 모두 2K 길이에서 만들어진다(정답 줄이 길어도): 글자 3개에 토큰 1개꼴 가짜 토크나이저로 실제 자료의 25칸 × 2048을 만든다 (Task 38)
5. `n_predict` 키가 없는 1~4차 기록을 지금 코드가 그대로 읽고 이어서 실행한다 (Task 39)

### Task 38: S8 실제 Sysmon 로그 해시 과제

**Files:** `scripts/fetch_data.sh`, `memcliff/sysmon.py`(새), `memcliff/config.py`(`Scenario.S8`만), `memcliff/tasks.py`, `memcliff/scoring.py`, `memcliff/cli.py`(`gen-tasks`만), `tests/fixtures/sysmon_tiny.csv`(새, 합성), `tests/test_sysmon.py`(새), `tests/test_scoring.py`, `tests/test_tasks.py`, `tests/test_scripts.py`, `tests/test_cli.py`

**Interfaces (Task 39·40이 쓴다):** `config.Scenario.S8 = "S8"`; `sysmon.SysmonLog`, `sysmon.load_sysmon(path)`, `sysmon.S8_ERROR_KINDS`, `sysmon.s8_error_kind(prompt, answer, distractors, output) -> str`; `build_tasks(..., sysmon=SysmonLog | None)`

**내용:**
1. `scripts/fetch_data.sh sysmon`: 위 주소를 받아 `data/sysmon/evtx_data.csv`에 둔다. 받은 파일의 크기와 sha256이 위 값과 다르면 `die`하고 대상 자리에 아무것도 남기지 않는다. 이미 맞는 파일이 있으면 받지 않고 "already complete". 받기 전에 출처·GPL-3.0·"자료와 과제 파일은 커밋하지 않는다"를 알리는 NOTICE를 찍는다. `all`은 essays, logs, sysmon. 맨 위 사용법 주석과 `-h`에 `sysmon`을 더한다
2. `memcliff/sysmon.py`:
   - 상수 `SYSMON_URL`, `SYSMON_BYTES = 4262506`, `SYSMON_SHA256`, `SYSMON_PATH = "data/sysmon/evtx_data.csv"`, `S8_N_CANDIDATES = 111`
   - `SYSMON_FIELDS` (이 순서 그대로; 실제 자료 머리줄에 모두 있다): `SystemTime, Computer, Channel, EventID, RuleName, UtcTime, ProcessGuid, ProcessId, Image, FileVersion, Description, Product, Company, OriginalFileName, CommandLine, CurrentDirectory, User, LogonGuid, LogonId, TerminalSessionId, IntegrityLevel, Hashes, ParentProcessGuid, ParentProcessId, ParentImage, ParentCommandLine, ImageLoaded, Signed, Signature, SignatureStatus, Protocol, Initiated, SourceIp, SourceHostname, SourcePort, DestinationIp, DestinationHostname, DestinationPort, TargetFilename, CreationUtcTime, EventType, TargetObject, Details, SourceProcessGuid, SourceProcessId, SourceImage, TargetProcessGuid, TargetProcessId, TargetImage, GrantedAccess, CallTrace, SubjectUserSid, SubjectUserName, SubjectDomainName, SubjectLogonId, TargetUserSid, TargetUserName, TargetDomainName, TargetLogonId, LogonType, LogonProcessName, AuthenticationPackageName, WorkstationName, IpAddress, IpPort, ShareName, ShareLocalPath, RelativeTargetName, ObjectType, AccessMask, AccessList, ServiceName, ImagePath, ServiceType, StartType, AccountName, PipeName, Query, QueryName, QueryResults`. 여기 없는 열(`EVTX_FileName`, `EVTX_Tactic`, 이름 없는 첫 열, 이벤트 머리의 `ProcessID` 등)은 줄에 넣지 않는다
   - `render_event(row: Mapping[str, str]) -> str`: `SYSMON_FIELDS` 순서로 `이름=값`을 빈칸 하나로 잇는다. 값은 `[\r\n\t]+`를 빈칸 하나로 바꾸고 양끝 공백을 뗀 것, 빈 값의 필드는 뺀다. 머리줄에 없는 필드도 뺀다. `Hashes`는 원문 그대로(대문자)
   - `@dataclass(frozen=True) S8Target(line_idx: int, image: str, utc_time: str, process_id: str, sha256: str)` (`sha256`은 소문자, 나머지는 원문)
   - `@dataclass(frozen=True) SysmonLog(lines: tuple[str, ...], candidates: tuple[S8Target, ...])` — `lines`는 CSV 행 순서로 행마다 `render_event` 한 줄
   - `parse_sysmon(text: str) -> SysmonLog`, `load_sysmon(path: Path, check_sha: bool = True) -> SysmonLog` (파일 바이트의 sha256이 `SYSMON_SHA256`과 다르면 두 값을 적은 `ValueError`). `csv.field_size_limit`을 충분히 올린다
   - 후보(파일 순서): `EventID`(양끝 공백 뗀 값)가 `"1"`이고 `Hashes`에 `SHA256=`+64자리 16진수가 있으며, 그 SHA256이 **파일 원문 전체**에서(대소문자 무시) 한 번만 나오고, (`UtcTime`, `ProcessId`, `Image`)가 전체 행에서 하나뿐인 행
   - `s8_slot_target(log: SysmonLog, depth_idx: int, rep: int) -> S8Target`: `k = depth_idx * REPS + rep`, `n = len(log.candidates)`, `log.candidates[round(k * (n - 1) / (len(DEPTHS) * REPS - 1))]` (파이썬 `round`, 짝수 쪽 반올림). 실제 자료에서 k=0 → 0, k=6 → 28, k=18 → 82, k=24 → 110
   - `s8_question(t: S8Target) -> str`: `f"What is the SHA256 hash of the process {t.image} started at {t.utc_time} with process ID {t.process_id}?"`
   - `make_s8_needle(log: SysmonLog, depth_idx: int, rep: int) -> Needle`: `Needle(Scenario.S8, key=t.image, value=t.sha256, sentence=log.lines[t.line_idx], question=s8_question(t))`
   - `build_sysmon_document(log: SysmonLog, target: S8Target, body_tokens: int, depth: float, tok: Tokenizer, counts: dict[str, int] | None = None) -> tuple[str, tuple[str, ...]]`: 아래 알고리즘. 반환은 (문서, 방해 값). `counts`는 줄 토큰 수 캐시(같은 로그로 여러 문서를 만들 때 넘긴다)
     ```
     T = 정답 줄, t = count(T)
     before = round(depth * max(body_tokens - t, 0)); after = max(body_tokens - t - before, 0)
     앞쪽: 줄 line_idx-1, -2, ... (고리: 0 다음은 마지막 줄) 를 count 합이 before를 넘지 않는 동안 붙인다.
           남은 틈 g > 0 이면 다음 줄의 끝부분(접미사) round(g * len(줄) / count(줄))자를 맨 앞에 붙인다 (0자 이하면 붙이지 않는다)
     뒤쪽: 줄 line_idx+1, +2, ... 를 같은 규칙으로, 마지막 줄은 앞부분(접두사)
     어느 쪽도 정답 줄까지 한 바퀴를 돌지 않는다 (돌아야 하면 ValueError)
     문서 = 앞쪽 줄들 + [T] + 뒤쪽 줄들, "\n"으로 잇는다
     ```
     방해 값: 문서에서 `SHA256=([0-9A-Fa-f]{64})(?![0-9A-Fa-f])`의 값 중 정답이 아닌 것, 소문자, 문서 순서, 중복 없이
   - `S8_ERROR_KINDS = ("correct", "refusal", "matched_distractor", "other_hash_same_line", "in_document", "partial", "fabricated")`, `s8_error_kind(prompt: str, answer: str, distractors: tuple[str, ...], output: str) -> str`: `scoring.score(S8, …)`로 채점해 이 순서로 처음 맞는 것: 정답 → `correct`; 추출 없음 → `refusal`; `matched_distractor` → `matched_distractor`; 추출값이 정답 줄(프롬프트에서 `SHA256=<정답>`이 든 줄, 대소문자 무시)의 `Hashes` 안 SHA256이 아닌 값(SHA1·MD5·IMPHASH 등) 중 하나 → `other_hash_same_line`; 추출값이 프롬프트의 최대 16진수 연속(8자 이상, 앞뒤가 16진수가 아님, 소문자) 중 하나 → `in_document`; `char_match >= scoring.PARTIAL_THRESHOLD` → `partial`; 나머지 → `fabricated`
3. `config.Scenario.S8 = "S8"` (주석: 실제 Sysmon 로그의 SHA256, 사후 5차)
4. `tasks.py`: `_BODY_BUILT`에 S8. `build_tasks(..., sysmon: SysmonLog | None = None)`: S8이 있는데 `sysmon`이 없으면 `ValueError("S8 tasks need sysmon")`. S8의 바늘은 `make_s8_needle`, 문서는 `_body_builder`의 S8 분기(`build_sysmon_document`, 줄 토큰 수 캐시는 시나리오마다 하나)로 `_fit_prompt`를 거친다. S8은 `seed`·`doc_shift`·`slot_start`를 쓰지 않는다(독스트링에 적는다). `Task.answer`는 소문자 SHA256, `Task.distractors`는 방해 값. `Task`의 필드는 바꾸지 않는다
5. `scoring.py`: S8은 64자리 16진수(앞뒤가 16진수 아님, 대소문자 무시) 첫 것, 없으면 S3과 같은 8자 이상 가장 긴 16진수, 소문자 비교. `char_match`는 S3처럼. `matched_distractor`는 S4·S7·S7h·S8. 모듈 독스트링에 S8(사후 5차, 등록 실행 뒤 추가)을 더한다. S1~S7h의 채점은 그대로
6. `cli.py` `gen-tasks`: `--sysmon` (기본 `data/sysmon/evtx_data.csv`, 도움말 "Sysmon CSV for S8"). 만들 것에 S8이 있으면 파일이 없을 때 `SetupError`(“run scripts/fetch_data.sh sysmon” 포함), `load_sysmon`의 sha256 불일치도 `SetupError`. 출력 줄은 다른 시나리오와 같은 꼴(`tasks/<모델>/S8.jsonl: 200 tasks, sha256 <앞 16자리>, …`)
7. 테스트:
   - 합성 CSV(행 10여 개, 실제와 같은 열 이름 일부와 `EVTX_FileName`·`EVTX_Tactic`·이름 없는 첫 열·`ProcessID` 포함, 줄바꿈·탭이 든 값, 빈 값, SHA256이 두 번 나오는 행, 키가 겹치는 행): `render_event`의 필드 순서·뺀 열·공백 처리, 후보 규칙(각 제외 사유마다 하나씩), `s8_slot_target`의 인덱스 공식, 질문 문장
   - `build_sysmon_document` (가짜 토크나이저): 정답 줄이 잘리지 않고 한 번 나옴, 위치 0이면 첫 줄·1이면 마지막 줄, 0.5면 앞뒤 토큰이 대략 같음, 가장자리 줄만 잘림(가운데 줄은 원문 그대로), 아주 긴 가장자리 줄(검토 초점 1), 고리 넘김, 한 바퀴를 넘으면 `ValueError`, 방해 값 규칙(정답 제외, 소문자, 순서, 중복 없음), 같은 칸은 길이가 늘어도 짧은 문서의 줄들을 그대로 품음
   - `build_tasks` S8: 200과제(8길이 × 25), 프롬프트 ±16, 결정성, `sysmon` 없이 `ValueError`, 기존 시나리오 바이트 고정 테스트 통과
   - 채점 S8: 정답(대문자 답, `SHA256=` 붙은 답, `Hashes` 전체 답 — 검토 초점 2), 방해 값 → `matched_distractor`, 앞 32자리만 → `partial`(검토 초점 3), 엉뚱한 64자리, 거절. `s8_error_kind`의 일곱 종류 각각
   - 실제 자료(없으면 건너뜀): sha256·크기, 4,633줄, 후보 111개, k=0·6·18·24의 인덱스, `SYSMON_FIELDS`가 모두 머리줄에 있음, 어느 줄에도 ` ProcessID=`·`EVTX_`가 없음, 후보 줄에 `SHA256=<대문자 정답>`, 글자 3개에 토큰 1개꼴 가짜 토크나이저로 25칸 × 2048과 한 칸 × 129024를 만듦(검토 초점 4)
   - `fetch_data.sh`: `sysmon`이 사용법에 있음, 맞는 파일이 있으면 받지 않음, 크기·sha256이 다르면 멈춤(내려받기는 가짜 `curl`이나 `file://` 주소로, 기존 시험 방식을 따른다)
   - `gen-tasks`: `--sysmon` 파일 없음·sha256 불일치 오류 문구

**커밋:** `feat: S8 scenario (real Sysmon log, SHA256 of a real process record), fetch_data sysmon`

### Task 39: 단계 25~27, S8 생성 상한 160

**Files:** `memcliff/config.py`, `memcliff/runner.py`, `memcliff/ask.py`(독스트링), (필요하면 `memcliff/cli.py`), `tests/test_config.py`, `tests/test_runner.py`, `tests/test_cli.py`

**Interfaces:** Task 38의 `Scenario.S8`을 쓴다. Task 40이 `PHASES`의 25~27을 쓴다.

**내용:**
1. `config.py`: `S8_N_PREDICT = 160`, `n_predict_for(scenario: Scenario | str) -> int` (S8이면 `S8_N_PREDICT`, 아니면 `N_PREDICT`). `PHASES`에 `Phase(25, "C3", F16_Q4_KVS, (Scenario.S6,))`, `Phase(26, "C3", F16_Q4_KVS, (Scenario.S8,))`, `Phase(27, "C1", F16_Q4_KVS, (Scenario.S8,))` (주석: 사후 5차, `run_post5`, 회전 켬). `POSTHOC_PHASES`에 25·26·27. `POSTHOC_BATCH12_PHASES`, `ROTATION_OFF_PHASES`는 그대로
2. `runner.build_payload`: `"n_predict": n_predict_for(task.scenario)`. 기록 한 줄마다 `"n_predict"` 키(그 요청의 상한)를 더한다. 이 키가 없는 이전 기록은 지금처럼 읽히고, 이어서 실행의 완료 판단도 그대로다
3. `ask.py` 독스트링의 "n_predict 64"를 "n_predict 64 (S8 160)"으로
4. `_model_scenarios`는 이제 Gemma 12B에 S6·S8, Llama 3.1 8B에 S8을 더한다. `_check_scenarios`(C1·C3의 `dry-run`·`placement-check`)는 그대로여야 한다
5. 테스트: 단계 표(27행), 사후 시도 수 25·26·27: 각 400, 단계 25~27의 `run` 칸 목록(1시나리오 × 8길이 × 25, KV 2개), `max(LENGTHS) + S8_N_PREDICT < CTX_SIZE`, 시나리오마다 `build_payload`의 `n_predict`(S8 160, 나머지 64), 기록의 `n_predict` 키, `n_predict` 없는 기록 파일로 이어서 실행(검토 초점 5), C1·C3의 `dry-run` 조건·시나리오 불변, 기존 단계의 `run` 칸 목록 불변

**커밋:** `feat: phases 25-27 (post-hoc batch 5), S8 n_predict 160 recorded per request`

### Task 40: 5차 비교 무리와 오답 종류 표, 실행 순서서 18단계

**Files:** `memcliff/posthoc.py`, `memcliff/cli.py`(`analyze-posthoc`의 콘솔 표, 필요하면), `docs/runbook.md`, `tests/test_posthoc.py`, (실행 순서서 테스트가 있는 곳)

**내용:**
1. `posthoc.py`: `POST5_RUN_ID = "run_post5"`. `DISTRACTOR_SCENARIOS`에 `"S8"` (1~4차 표에는 S8 쪽이 없어 값이 바뀌지 않는다). `POSTHOC_BATCH5_COMPARISONS` = `docs/posthoc_plan.md` 5차 "비교 목록" 그대로: `gemma_q4_vs_f16_S6`(단계 25 C3 S6), `gemma_q4_vs_f16_S8`(단계 26 C3 S8), `llama8b_q4_vs_f16_S8`(단계 27 C1 S8), 모두 주, A = q4_0-q4_0, B = f16-f16, 길이 8개, 200쌍
2. `analyze_posthoc(..., batch5=POSTHOC_BATCH5_COMPARISONS)`: 5차 Holm(주 3)·interim, `summary.json`의 `"batch5"`(`"batch4"` 뒤, 같은 꼴: plan, exploratory, method, holm, interim, interim_reasons, status_counts, comparisons, tables, 그리고 아래 `reference`), `BATCH5_TABLES = {"comparisons": "comparisons_batch5.csv", "success_by_length": "success_by_length_batch5.csv", "errors_by_length": "errors_by_length_batch5.csv", "reference_by_length": "reference_by_length_batch5.csv"}`. `has_errors`와 콘솔 표에 5차를 더한다. 1~4차의 키와 값은 그대로(테스트)
3. `errors_by_length_batch5.csv`: S8 쪽마다(상태 ok) 열 `run_id, job, combo, kv, scenario, length, n_valid` + `S8_ERROR_KINDS` 일곱 개의 개수(합 = `n_valid`). 유효한 시도마다 그 과제 파일(작업 폴더 `tasks/<모델>/S8.jsonl`)의 프롬프트·정답·방해 값과 출력으로 `s8_error_kind`. 과제 파일이 없거나 과제 키가 없으면 그 쪽은 행을 내지 않고 `batch5.errors_problems`에 적는다
4. 기술 비교용 `reference_by_length_batch5.csv` (`_length_table`과 같은 열, 검정 없음): run1 단계 1 C1 f16-f16 S3, run1 단계 4 C3 f16-f16 S3, run_post4 단계 21 C3 f16-f16 S7h, run1 단계 5 C1 f16-f16 S6, run1 단계 5 C1 q4_0-q4_0 S6. 읽지 못한 쪽은 빠지고, `batch5.reference`에 쪽마다 (run_id, phase, combo, kv, scenario, status)를 적는다
5. `docs/runbook.md` 18단계 (한국어, 17단계와 같은 꼴, "한 줄씩 붙여 넣는다", 서버에서; 4차 두 창이 모두 끝나고 4차 묶음을 만든 뒤):
   - 준비: `git pull`, `git log -1 --oneline`, `bash scripts/fetch_data.sh sysmon`(약 4.3 MB, GPL-3.0 안내), `ls -l data/logs/openssh.log`(없으면 `bash scripts/fetch_data.sh logs`), `sha256sum data/logs/openssh.log`(`89eee9e36c182722f9fadc6e5617a4818ffc66109e7e222b8f9e8b78fc3aa2f3`이어야 하고, 다르면 멈추고 집으로), `python -m pytest -q`(sysmon 자료를 받은 뒤라 S8 실제 자료 시험도 돈다), `python -m memcliff check --gpus 0,1 --run-id run_post5`
   - 과제 만들기 (어떤 `run`도 돌고 있지 않을 때, `--scenarios` 꼭): `gen-tasks --model-id gemma3-12b-q4km --scenarios S6,S8 --gpus 0,1`(출력 두 줄의 sha256 적기), `date`, `gen-tasks --model-id llama31-8b-q4km --scenarios S8 --gpus 0,1`, `date`(Llama 3.1 채팅 틀의 날짜, 17단계와 같은 주의). 기존 과제 파일은 바이트 그대로, manifest에 항목만 더해진다
   - 창 A (약 9.5시간): `echo "rot=..."`(unset), `python -m memcliff run --phases 25,27 --gpus 0,1 --port 8090 --run-id run_post5 2>&1 | tee -ai results/console_post5_A.log`
   - 창 B (약 6.5시간): `echo`, `python -m memcliff run --phases 26 --gpus 2,3 --port 8091 --run-id run_post5 2>&1 | tee -ai results/console_post5_B.log`
   - 확인은 9단계와 같다(`ctx` 모두 `131072`). S8 상한 확인: 단계 26·27의 기록에서 `"n_predict": 160`만 나오는지 보는 `grep` 한 줄(실제 기록 파일 경로로)
   - 묶기 `bundle --run-id run_post5`, 집 `E:\memcliff-results\batch5`로 scp(묶음 1개 + `tasks/gemma3-12b-q4km`, `tasks/llama31-8b-q4km`), `Get-FileHash`, 묶음 풀기(`results/run_post5`), 과제 폴더 넣기(17단계와 같은 꼴: `tasks_before_batch5` 백업, `sha256sum`, `cp`, `sha256sum -c`, `FAILED`면 되돌리고 `analyze-posthoc`를 돌리지 않는다), `analyze-posthoc`(5차는 `batch5`와 `*_batch5.csv`)
   - 확인 도우미(16단계)는 5차 자료에 쓰지 않는다. 과제 파일은 GPL 자료를 담으므로 저장소나 공개 페이지에 올리지 않는다
6. 테스트: 5차 비교의 쪽·짝 수(200), 무리별 Holm(주 3), interim, 오답 종류 표(가짜 S8 실행 폴더와 과제 파일, 종류 합 = n_valid, 과제 파일 없음), 기준 표(없는 쪽은 빠지고 상태가 남음), 1~4차 출력 불변, `has_errors`, 실행 순서서 18단계 명령이 실제 옵션으로 파싱되는지

**커밋:** `feat: analyze-posthoc batch 5 (S8 error kinds, reference table); runbook step 18`
