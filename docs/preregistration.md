---
tags:
  - memorycliff/preregistration
작성 날짜: 2026-11-13
원본: docs/design.md (2026-11-12 승인) 5절·6절, memcliff/scoring.py
---
# 기억 절벽 (Memory Cliff) — 사전 등록

> [!important] 등록 시각
> **이 파일을 저장소에 추가한 git 커밋이 등록 시각이다** (`git log --diff-filter=A -- docs/preregistration.md`).
> 실험 명령 `run`·`rerun-subset`·`memory-curve`는 이 파일이 커밋돼 있고 커밋 이후 바뀌지 않았을 때만 실행된다 (`memcliff/cli.py`의 `_preregistration_committed`).
> 연구실 서버에서의 첫 `run` 전에 검토로 고친 경우에는 그 커밋과 이유를 맨 아래 "변경 기록"에 적는다. **등록된 코드 버전은 첫 단계 1 실행의 `results/<run_id>/phase1/job_meta.json`에 남는 `repo.commit`**이다 (그 커밋의 이 파일이 최종 등록본).
> 첫 `run` 뒤에 바꾸는 것은 모두 "변경 기록"에 이유와 날짜를 적고, 결과 보고에서 따로 표시한다 (설계 6-5).

## 1. 무엇을 재는가
llama.cpp `llama-server`에서 KV 캐시 압축 조건(K 형식-V 형식)을 바꿔 가며, 긴 문서 속에 숨긴 문장·숫자·해시를 찾게 하고 성공률·실패 모양·메모리·속도를 잰다.

| 조합 | 모델 | 가중치 | KV 조건 (K-V) |
| --- | --- | --- | --- |
| C1 | Llama-3.1-8B Instruct | Q4_K_M | f16-f16, q8_0-q8_0, q4_0-q4_0, q4_0-f16 (K만), f16-q4_0 (V만), q8_0-q4_0 (K8·V4) |
| C2 | Llama-3.1-8B Instruct | Q8_0 | f16-f16, q8_0-q8_0, q4_0-q4_0 |
| C3 | Gemma 3 12B Instruct | Q4_K_M | f16-f16, q8_0-q8_0, q4_0-q4_0 |

실행 순서(설계 6-1-1, GPU 시간이 모자라면 뒤에서부터 뺀다): 1) C1 기본 3조건 × S1·S2·S3·S3c, 2) C1 K만·V만·K8V4 × S1~S3, 3) C1 기본 3조건 × S6, 4) C3 기본 3조건 × S1~S3, 5) C2 기본 3조건 × S1~S3, 6) C1 기본 3조건 × S4, 7) 메모리 곡선(각 조합). 마지막에 재현성 확인 240회.

## 2. 가설 (설계 5절, 실험 전에 고정)
| | 가설 | 판정 | 구분 |
| --- | --- | --- | --- |
| H1 절벽이 있다 | 작은 모델도 서서히가 아니라 절벽처럼 실패한다 | 3-3의 절벽 정의(이웃한 길이 사이 50%p 이상 하락)로 판정하고 곡선·위치별 지도로 기술 (4-1) | 판정·기술 (검정 없음) |
| H2 압축이 절벽을 당긴다 | 믿을 수 있는 길이: 4비트 ≤ 8비트 ≤ 압축 없음 | q4_0-q4_0 대 f16-f16, S1·S2·S3 합산 짝지은 검정 (4-1). 8비트가 압축 없음과 같으면 "공식 안내가 맞다"로 보고 | **확증** |
| H3 무작위부터 잊는다 | 믿을 수 있는 길이: 해시 < 숫자 < 문장. 해시가 먼저 잊히는 이유는 답이 길어서가 아니라 무작위라서다 | S3c(토큰 수를 맞춘 구절) 대 S3(해시) 짝지은 검정 (4-1): 구절이 더 오래 버티면 무작위성이 원인 | **확증** |
| H4 K와 V는 다르게 망가진다 | K만 압축이 V만 압축보다 해롭다. K는 "못 찾음", V는 "몇 글자 틀림"으로 나타난다 | K만 대 V만 짝지은 검정 (4-1) + 실패 모양 기술 | **확증** (실패 모양은 기술) |
| H5 압축의 역설 | 작은 GPU에서 4비트는 들어가는 길이를 늘리지만, 믿을 수 있는 길이가 그보다 짧으면 순손해 | GPU 크기별 (들어가는 길이, 믿을 수 있는 길이) 표 (4-2) | 탐색 |
| H6 메모리는 덜 줄어든다 | 압축하면 계산용 임시 메모리가 늘어서, 실제 GPU 메모리 절감이 KV 캐시 이론 절감보다 작다. 속도도 느려진다 | H6 비율 < 1 (3-6) | 탐색 |
| H7 조용한 실패 | 틀릴 때 "모르겠다"가 아니라 그럴듯한 틀린 값을 낸다 | 실패 모양 분류 (4-2) | 탐색 |
| H8 구조에 따라 다르다 | Gemma는 Llama와 다른 절벽을 보인다 | 두 모델의 압축 없음 대비 변화 비교 (4-2) | 탐색 |

- **확증용**: C1(Llama 4비트 가중치)의 H2·H3·H4. 검정 3개, Holm 보정, 유의수준 α = 0.05.
- **H1**은 검정하지 않는다. 3-3의 절벽 정의로 판정하고, 길이별 성공률 곡선과 위치별 색칠 지도로 기술한다.
- **탐색용**: H5~H8, 정답 확률(1등·2등 후보) 분석, S4·S6, C2·C3, 길이별 비교, 확증 검정의 다른 시나리오 반복. 결과에 "탐색"으로 표시하고 보정하지 않는다.

## 3. 정의
### 3-1. 분석 단위와 성공률
- **시도** = (조합, KV 조건, 시나리오, 문서 길이, 위치, 반복). 성공은 0 또는 1 (5절 채점 규칙의 `correct`).
- **길이**: 2,048 · 4,096 · 8,192 · 16,384 · 32,768 · 65,536 · 98,304 · 129,024 토큰 (각 모델의 토큰 수로 잼). **위치**: 0 · 0.25 · 0.5 · 0.75 · 1.0. **반복**: 5회.
- **판정 단위**: 길이마다 위치 5곳 × 반복 5회 = **25회를 합쳐서** 판정한다. 위치별 색칠 지도는 함께 보이고, 특정 위치만 무너지면 따로 표시한다. 길이 간격이 고르지 않은 점(2K→4K는 2배, 96K→128K는 1.33배)은 해석할 때 함께 적는다.
- **성공률**: 길이별 25회 중 성공 비율 + Wilson 95% 신뢰구간 (z = 1.96). 무효 시도(6절)는 분모에서 빼고 실제 n을 함께 적는다.

### 3-2. 믿을 수 있는 길이 (절대 기준)
- 가장 짧은 길이(2K)부터 **그 길이까지 모든 길이에서** 성공률이 90% 이상인 가장 긴 길이. 중간에 한 번 90% 아래로 떨어지면 그 뒤에 다시 올라가도 늘어나지 않는다.
- 2K에서 이미 90% 미만이면 "없음".
- 메모리 부족 칸(6절)에 닿으면 거기서 멈추고 "X 이상 (그다음 길이부터 메모리 부족)"으로 적는다.
- **기준 민감도**: 80%, 95% 기준으로도 계산해 부록에 보고한다.

### 3-3. 절벽 (절대 기준)
- 이웃한 두 길이 nᵢ < nᵢ₊₁ 사이에서 성공률이 **50%p 이상** 떨어지는 지점: rate(nᵢ) − rate(nᵢ₊₁) ≥ 0.50. 25회 기준으로는 성공 수가 13 이상 줄어드는 경우다.
- 짧은 쪽부터 찾아 첫 구간을 절벽으로 보고하고, 두 길이와 두 길이의 비율(nᵢ₊₁ / nᵢ)을 함께 적는다.
- 한쪽이 메모리 부족인 구간은 판정하지 않는다.

### 3-4. 압축 영향 시작 길이 (상대 기준)
- 같은 조합·같은 시나리오의 f16-f16과, 같은 (길이, 위치, 반복)의 시도끼리 짝짓는다 (같은 문서·같은 정답, "같은 판 원칙"). 길이 하나에서 25쌍.
- 맥니마 정확 검정(양측, 불일치 쌍 b·c에 대한 이항 검정)으로 **p < 0.05이고 압축 조건의 성공률이 더 낮은** 가장 짧은 길이. 보정하지 않는 기술용 값이다.
- 두 조건 중 하나라도 메모리 부족인 길이에서는 판정하지 않는다 ("기준선이 안 들어가는 길이에서는 판정 불가").
- **검정력의 한계**: 25쌍에서 양측 맥니마 정확 검정이 p < 0.05가 되려면 불일치 쌍이 적어도 6 대 0이어야 한다 (6:0이면 p = 0.031, 5:0이면 p = 0.0625). 즉 가려낼 수 있는 가장 작은 차이는 **24%p**이고, 실제 차이가 20%p일 때의 검정력은 낮다. 차이가 보이지 않으면 "차이 없음"이 아니라 "가려내지 못함"으로 쓴다.

### 3-5. 들어가는 길이 (계산값)
- 메모리 곡선(설계 6-4)의 `status == "ok"` 점만 쓴다. 조합·KV 조건별로, 이 실행이 쓴 GPU 메모리 `loaded_mib − idle_mib`를 서버 최대 길이(ctx)에 대해 **최소제곱 직선**으로 맞춘다.
- GPU 크기 G (8, 12, 24 GiB)와 화면·운영체제 여유 r에 대해, 직선이 (G − r) × 1024 MiB에 닿는 ctx를 1,024 단위로 내리고 0 ~ 131,072로 자른다. **여유 r = 1.0 GiB**, 0.5 ~ 1.5 GiB 범위도 함께 보인다.
- **들어가는 문서 길이 = 그 ctx − 2,048** (질문·답 자리, 설계 6-2의 129,024 = 131,072 − 2,048과 같은 규칙).
- 모델 전체를 GPU에 올리는 경우만 센다. 모든 들어가는 길이는 "계산" 값으로 표시한다 (실측과 섞지 않음).

### 3-6. H6 비율
- 같은 조합·같은 ctx에서: H6 비율 = (f16-f16 대비 실제 절감 MiB) ÷ (KV 캐시 이론 절감 MiB).
  - 실제 절감 = (f16-f16의 `loaded_mib − idle_mib`) − (그 조건의 `loaded_mib − idle_mib`)
  - 이론 절감 = f16-f16의 KV 캐시 MiB × (1 − 이론 비율). 이론 비율: q8_0 = 8.5/16, q4_0 = 4.5/16, f16 = 1. K·V가 다른 조합은 K와 V 비율의 평균 (K·V가 반씩).
- 비율 < 1 이면 H6 지지. 판정은 두 조건이 모두 `status == "ok"`인 **가장 큰 ctx**에서 하고, 다른 ctx의 값은 표로 함께 보인다.
- 속도: 조건별 문서 읽기 속도(`prompt_per_second`)·답 생성 속도(`predicted_per_second`)의 중앙값을 f16-f16과 나란히 기술한다.

## 4. 검정과 분석 계획 (설계 6-8)
### 4-1. 확증 검정 3개 (C1, Holm, α = 0.05)
모든 검정은 같은 문서·같은 정답으로 짝지은 맥니마 정확 검정(양측)이다. b = A만 성공, c = B만 성공인 쌍의 수, p = `binomtest(b, b + c, 0.5)`의 양측 p값 (b + c = 0이면 p = 1). 두 조건 중 하나라도 무효이거나 메모리 부족인 쌍은 뺀다. 가설은 **Holm 보정 p < 0.05이고 차이가 가설 방향일 때** 지지된다. 3개 p값을 함께 Holm 보정한다.

| | 비교 | 쌍 |
| --- | --- | --- |
| H2 | C1 q4_0-q4_0 대 f16-f16, S1·S2·S3를 합쳐 같은 (시나리오, 길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: q4_0-q4_0의 성공이 적다 | 600쌍 |
| H3 | C1 q4_0-q4_0: S3c 대 S3, 같은 (길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: S3c의 성공이 많다 | 200쌍 |
| H4 | C1 S3: q4_0-f16 (K만) 대 f16-q4_0 (V만), 같은 (길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: K만의 성공이 적다 | 200쌍 |

- **H1은 검정하지 않는다.** C1의 KV 조건 × 시나리오마다 길이별 성공률 곡선에서 3-3의 절벽(이웃한 두 길이 사이 50%p 이상 하락)이 있는지로 판정하고, 절벽이 있는 곡선과 그 위치(두 길이, 비율), 위치별 색칠 지도를 기술한다. 하나라도 절벽이 있으면 "작은 모델에서도 절벽이 관찰됨", 모두 서서히 떨어지거나 떨어지지 않으면 그대로 보고한다.
- H2의 시나리오별(S1, S2, S3 각각 200쌍) 결과는 탐색으로 함께 보고한다.
- H4를 S3로 정한 이유: 지현(보안 담당)이 실제로 묻는 "한 글자도 틀리면 안 되는" 값이고, 설계가 압축 영향이 가장 먼저 보일 것으로 본 종류다. 같은 비교의 S1·S2 결과는 탐색으로 함께 보고한다.
- H3의 순서(해시 < 숫자 < 문장)는 S1·S2·S3의 믿을 수 있는 길이와 짝지은 비교(S3 대 S2, S2 대 S1)로 탐색 보고한다.
- H2의 8비트(q8_0-q8_0 대 f16-f16) 비교는 탐색이다. 차이가 가려지지 않으면 "공식 안내와 어긋나는 증거를 찾지 못함"으로 쓴다.
- H4의 실패 모양: K만·V만 조건의 실패(정답이 아닌 시도) 중 `refusal`("못 찾음")과 `partial`("몇 글자 틀림")의 비율, 글자별 일치율(`char_match`)을 Wilson 95% 신뢰구간과 함께 기술한다. 검정은 위의 합산 성공률로만 한다.

### 4-2. 효과 크기와 탐색 분석
- **효과 크기**: p값만이 아니라 성공률 차이 (b − c) / n와 그 95% 신뢰구간을 함께 보고한다. 신뢰구간은 짝지은 비율 차이에 대한 Agresti–Min 방법(2×2 표의 네 칸에 0.5씩 더한 뒤 Wald 구간)이다. 믿을 수 있는 길이의 비율(예: 128K → 32K = 4배 감소)도 함께 적는다.
- **H5**: GPU 8·12·24 GiB × 여유 0.5·1.0·1.5 GiB마다, KV 조건별 (들어가는 문서 길이, 믿을 수 있는 길이) 표. 쓸 수 있는 길이 = min(들어가는 문서 길이, 믿을 수 있는 길이). 4비트의 쓸 수 있는 길이가 f16-f16보다 길면 "이득", 같으면 "무익", 짧으면 "순손해". 들어가는 길이는 계산, 믿을 수 있는 길이는 실측으로 표시한다.
- **H7**: 실패한 시도 중 그럴듯한 틀린 값(`partial` + `wrong_value`)의 비율과 Wilson 95% 신뢰구간. 50%를 넘으면 "조용한 실패가 많다"로 기술한다.
- **H8**: C3(Gemma)와 C1(Llama)의 압축 없음 대비 변화(믿을 수 있는 길이의 비율, 압축 영향 시작 길이)를 나란히 기술한다.
- **정답 확률**: 답의 각 토큰에서 1등·2등 후보 확률과 그 차이가 절벽 전에 줄어드는지 기술한다 (조기 경보, 후속 연구 재료).
- **재현성**: `rerun-subset` 240회(C1 f16-f16·q4_0-q4_0 × S1~S3 × 반복 0 × 모든 위치·길이)와 원래 시도의 출력이 글자까지 같은 비율을 보고한다.
- 모든 숫자에 출처 종류를 붙인다: **실측 / 계산(작은 GPU 환산) / 논문 수치**.

## 5. 채점 규칙 (memcliff/scoring.py, 실험 시작 후 바꾸지 않음)
요약:
- **S1 문장**: 정규화(소문자, 앞뒤 공백·따옴표·마침표 제거, 공백 한 칸으로)한 출력이 정규화한 정답을 포함하면 정답. 틀린 경우 출력이 비었거나 거부 표현(아래 목록)을 포함하면 `refusal`, 아니면 `wrong_value`. 포함 여부만 보므로 부정문("not smoked paprika")도 정답으로 센다 (알려진 한계).
- **S2·S4 숫자**: 한 글자 구분자(쉼표·공백·하이픈)로 묶인 숫자 덩어리(합쳐서 5~9자리)를 먼저 이어 붙이고("4,817,305" → "4817305"), 다른 숫자와 붙지 않은 정확히 7자리를 뽑는다. 없으면 5~9자리. 뽑은 값이 정답과 같으면 정답.
- **S3 해시**: 다른 16진 글자와 붙지 않은 정확히 32자 16진 문자열(대소문자 무시)을 뽑는다. 없으면 8자 이상 가장 긴 16진 덩어리. 소문자로 비교.
- **S3c 구절**: 문장부호·따옴표·마크다운 글자를 공백으로 바꾸고 소문자·공백 정리 후, 출력이 정답 구절을 포함하면 정답. 아니면 정답의 불용어가 아닌 단어가 하나라도 출력에 있을 때만 "값을 냈다"로 보고(`partial`/`wrong_value`), 없으면 `refusal`.
- **S6 IP**: 앞뒤가 숫자·"숫자."와 붙지 않은 첫 IPv4 주소(문장 끝 마침표는 허용).
- **글자별 일치율** (`char_match`): S2·S3·S4·S6은 max(0, 1 − 편집 거리(뽑은 값, 정답) / 정답 길이). S3c는 정답 단어와 출력 단어의 최장 공통 부분열 길이 ÷ 정답 단어 수. 정답이면 1.0, 값을 뽑지 못하면 없음, S1은 늘 없음.
- **실패 모양**: 정답 → `correct`; 값을 뽑았으면 일치율 ≥ 0.5이면 `partial`("몇 글자 틀림"), 아니면 `wrong_value`("다른 값"); 값을 뽑지 못하면 `refusal`("거부·못 찾음"). S2·S3·S4·S6은 거부 표현을 보지 않는다.
- **닮은꼴에 걸림** (`matched_distractor`): S4에서 틀렸고 뽑은 값이 문서 속 닮은꼴 값 중 하나와 같으면 참.

정확한 규칙 (scoring.py 모듈 설명 그대로):
```text
Normalization
    ``normalize`` (S1): lowercase; repeatedly strip surrounding whitespace,
    straight/curly quotes (' " ‘ ’ “ ”) and periods from both
    ends; collapse every internal whitespace run to a single space.
    ``normalize_s3c`` (S3c, applied to both output and answer): lowercase;
    replace every character in S3C_PUNCT (punctuation, quotes and markdown
    characters, anywhere in the text) with a space; collapse whitespace runs
    to a single space; strip both ends.

Per scenario
    S1  correct iff normalize(output) contains normalize(answer). No value is
        extracted; ``char_match`` is None.
    S2, S4  first, digit groups joined by single separators are collapsed:
        every maximal match of ``\d{1,4}([, -]\d{2,4})+`` that is not
        adjacent to another digit (each separator is exactly one ",", space
        or "-") and whose digits total 5-9 is replaced by its digits alone
        ("4,817,305" -> "4817305", "481-7305" -> "4817305").
        Then extract the first run of exactly 7 digits not adjacent to another
        digit; if none, the first run of 5-9 digits not adjacent to another
        digit. Correct iff the extracted value equals the answer.
    S3  extract the first run of exactly 32 hex chars (case-insensitive) not
        adjacent to another hex char; if none, the longest hex run of length
        >= 8 (first one on ties, same boundary rule). Compared lowercase.
    S3c correct iff normalize_s3c(output) contains normalize_s3c(answer) as a
        substring. Otherwise the output counts as "extracted" (extracted value
        = normalize_s3c(output)) iff at least one answer word that is not in
        STOPWORDS appears as a word of normalize_s3c(output). Refusal patterns
        are not consulted for S3c.
    S6  extract the first IPv4 dotted quad (1-3 digits per octet) that is not
        preceded by a digit or "digit." and not followed by a digit or
        ".digit" (so an address inside a longer dotted string yields nothing;
        a sentence-final period is allowed).

char_match (only when a value was extracted; None otherwise and always for S1;
1.0 whenever the answer is correct)
    S2, S3, S4, S6: max(0, 1 - levenshtein(extracted, answer) / len(answer)),
        case-insensitive; levenshtein = unit-cost insert/delete/substitute
        edit distance over characters.
    S3c: LCS(answer words, output words) / number of answer words, where LCS
        is the length of the longest common (not necessarily contiguous)
        subsequence of words after normalize_s3c.

Failure shape
    correct -> "correct".
    value extracted -> "partial" if char_match >= 0.5, else "wrong_value".
    nothing extracted -> "refusal".
    S1 (no extraction): "refusal" if normalize(output) is empty or contains a
        REFUSAL_PATTERNS entry, else "wrong_value".
    For S2/S3/S4/S6 refusal patterns are not consulted: a value is graded if
    present, otherwise the outcome is "refusal".

matched_distractor
    S4 only: True iff the answer is not correct and the extracted value equals
    one of the task's distractor values. False for every other scenario.

REFUSAL_PATTERNS (S1 only, substrings of the normalized output):
    "not mentioned", "does not mention", "doesn't mention", "no mention",
    "not provided", "no information", "not found", "cannot find", "can't find",
    "could not find", "unable to", "i don't know", "unknown", "not specified",
    "not stated"
STOPWORDS (S3c): the a an of at in on by to from past above below under over
    near across through along beside beyond toward into
S3C_PUNCT (S3c, each replaced by a space): * ` , ; : ! ? ( ) [ ] { } < > " ' ‘ ’ “ ” . _ # ~ |
PARTIAL_THRESHOLD = 0.5
```

## 6. 데이터 처리
- **시도 하나에 기록이 여러 줄**이면(요청 실패 뒤 다시 돌린 경우) **마지막 줄**을 쓴다.
- **`valid = false`인 시도는 뺀다**: 응답이 잘렸거나(`truncated`), 읽은 토큰 수가 과제의 토큰 수와 ±2 넘게 다르거나(`failure = "invalid"`), 요청이 실패한 경우(`failure = "request"`). 조건별 무효 수를 함께 보고한다.
- **K/V 불일치 (`kv_mismatch`)**: 한 실행(`--run-id`)에서 상태 줄 중 하나라도 `kv_mismatch`인 조건(요청한 K/V 형식과 로그의 형식이 다르거나 대체 경고가 나온 조건)은 그 실행에서 전부 뺀다. 빌드를 고친 뒤 **새 `--run-id`로 다시 잰 실행**(같은 과제: `job_meta.json`의 과제 파일 sha256이 같아야 함)이 있으면 그 조건은 그 실행의 결과로 바꾼다. 다시 잰 사실과 이유는 변경 기록과 결과 보고에 적는다.
- **그 밖의 상태 줄은 조건을 빼지 않는다**: 같은 조건에 `error`·`oom` 줄이 나중에 붙어도(이어서 실행하다 서버가 잠시 안 켜진 경우 등) 그 조건의 유효한 기록은 모두 쓴다. `error`·`oom` 줄은 이유와 함께 보고한다.
- **메모리 부족 칸**: (조합, KV 조건, 길이) 칸은 **그 길이에 유효한 기록이 하나도 없고, 그 길이가 그 조건의 어느 상태 줄이든 `oom_lengths`에 있을 때** "메모리 부족"으로 표시한다. 그 길이에서는 상대 기준·H2 판정을 하지 않는다. "압축 없이는 못 넣는다"는 것 자체를 결과로 보인다. 유효한 기록이 일부만 있는 길이는 그 기록으로 성공률을 내고 실제 n을 함께 적는다.
- **줄인 서버 최대 길이**: 각 시도 기록에는 그 시도를 처리한 서버의 최대 길이 `ctx`가 있다. `ctx` < 131,072인 시도는 "줄인 서버 최대 길이에서 잰 시도"(서버 최대 길이 고정에서 벗어남)로 결과 표에 표시한다.
- **GPU 함께 사용**: `shared_gpu = true`인 조건은 표시한다. 정확도는 그대로 쓴다(계산 결과는 다른 프로세스와 무관). 그 조건의 속도·메모리 값과 **메모리 부족 결과(`ctx_used`, `oom_lengths`)**는 다른 프로세스 때문에 달라졌을 수 있으므로 따로 표시한다.
- **버전 묶음**: 결과 폴더(`phase<N>`, `dry_run`, `copy_check`, `rerun`)마다 처음 시작할 때 `job_meta.json`에 과제 파일 sha256, 저장소 커밋과 수정 여부, `llama-server --version`, 빌드 옵션, 모델 파일을 기록하고, 이어서 실행할 때 하나라도 다르면 실행을 거부한다 (한 폴더에 여러 버전이 섞이지 않게). 분석은 모든 단계가 같은 과제 sha256과 등록된 커밋으로 실행됐는지 확인하고, 다르면 표시한다. `check`는 실행할 때마다 `env-<UTC 시각>.json`을 새로 남긴다.
- **메모리 곡선**은 `status == "ok"`인 점만 쓴다 (`kv_mismatch`·`oom`·`error`는 뺌).

## 7. 고정 조건 (설계 6-3)
- **llama.cpp**: 태그 **b12342** (`memcliff/LLAMA_CPP_VERSION`). CUDA 빌드 옵션 `-DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"` (`scripts/build_llamacpp.sh`). 빌드 옵션·버전·모델 파일 sha256·GPU·드라이버는 `results/<run_id>/env-<UTC 시각>.json`(최신본은 `env.json`)에, 각 결과 폴더의 버전은 `job_meta.json`에 기록한다.
- **서버**: `-c 131072`(메모리 부족일 때만 한 단계씩 줄임: 131,072 → 100,352 → 67,584 → 34,816 → 18,432 → 10,240 → 6,144 → 4,096, 각 길이 + 2,048), `-fa on`, `--parallel 1`, `-ngl 999`(모델 전체 GPU), `-ctk`·`-ctv` = 조건의 K·V 형식, 그리고 `--help`에 있으면 `--cache-ram 0`, `--no-context-shift`, `--no-cache-prompt`, `-fit off`(메모리에 맞춰 설정을 몰래 바꾸지 않게), `-lv 4`(KV 캐시 줄을 로그에 남기게).
- **요청**: 한 번에 하나, `temperature 0`, `top_k 1`, `seed 20261208`, `n_predict 64`, `n_probs 2`, `cache_prompt false`.
- **프롬프트**: 각 모델의 채팅 템플릿(`/apply-template`)으로 감싼 `문서 + "\n\n" + 질문 + " Answer with the exact value only."`. 질문 문구는 시나리오마다 하나로 고정. 프롬프트 토큰 수는 목표 길이 ±16 토큰.
- **점검**: 요청마다 잘림 여부와 읽은 토큰 수 확인. 서버 시작 직후, 첫 응답 직후(대체 경고는 첫 커널 실행 때 나옴), 조건 끝에 로그의 K/V 형식과 대체 경고를 확인하고, 어긋나면 그 조건을 `kv_mismatch`로 멈춘다.
- 측정 중 GPU 혼자 사용 (다른 프로세스는 기록).

## 8. 변수 (설계 6-7)
- **독립 변수**: KV 압축 (6조건), 문서 길이 (8단계), 숨긴 위치 (5곳), 숨기는 것 종류 (S1·S2·S3·S3c, 추가로 S4·S6), 모델 (Llama-3.1-8B, Gemma 3 12B), 가중치 압축 (Q4_K_M, Q8_0; Llama만), 문서 종류 (에세이, 닮은꼴 이름-값, 실제 로그).
- **종속 변수**: 성공 여부, 성공률(+Wilson 95%), 믿을 수 있는 길이, 절벽, 압축 영향 시작 길이, 글자별 일치율, 실패 모양, 정답 토큰 확률(1·2등), 메모리(KV 캐시·계산 버퍼·전체), 들어가는 길이(계산), 속도(읽기·생성).
- **통제 변수**: 7절의 고정 조건, 같은 판 원칙, 고정 질문 문구.

## 9. 숨기는 것과 문서 (실험 전에 고정)
- **같은 판 원칙**: 숨기는 것은 (시나리오, 위치 번호, 반복 번호)로만 정해지고 길이·조건과 무관하다. 과제 파일은 모델마다 한 번 만들고(`gen-tasks`, 그 모델의 토크나이저로 길이를 잼) 모든 KV 조건에서 그대로 쓴다. 파일별 sha256은 `tasks/<model_id>/manifest.json`.
- **문서 재료**: Paul Graham 에세이 49편 (github.com/gkamradt/needle-in-a-haystack, 커밋 `021385d68d3202e37893e9d3cd29011c569abe30`의 `needlehaystack/PaulGrahamEssays`, `scripts/fetch_data.sh`가 내용 sha256을 확인). 반복 번호마다 다른 에세이에서 시작한다.
- **S1**: "The secret ingredient in {사람}'s {요리} is {재료}." / "What is the secret ingredient in {사람}'s {요리}?"
- **S2**: "The access code for the {장소} is {7자리 숫자}." / "What is the access code for the {장소}?"
- **S3**: "The checksum of {파일 이름} is {소문자 16진 32자}." / "What is the checksum of {파일 이름}?"
- **S3c**: "The motto of the {마을} {활동} Club is "{구절}"." — 구절은 문법 규칙(빈칸 채우기)으로 만든 자연스러운 영어 구절이고, **그 모델 토크나이저로 잰 토큰 수가 같은 (위치, 반복)의 S3 해시 토큰 수와 같다**. 유명한 문장은 쓰지 않는다.
- **S4 닮은꼴**: 에세이 사이에 "The access code for server-NNNN is DDDDDDD." 형식의 문장을 본문 토큰 256개마다 하나, **max(4, 본문 토큰 수 // 256)개** 고르게(깊이 (i + 0.5)/n) 넣고, 같은 형식의 정답 문장을 정해진 위치에 넣는다. 서버 이름은 서로·정답과 다르고, 값도 서로·정답과 다르다.
- **S6 로그**: 공개 OpenSSH 로그(기본: Loghub "SSH", `data/logs/openssh.log`의 앞 20,000줄)를 반복 번호 줄부터 이어 붙이고, 정답 줄 "sshd[PID]: Accepted publickey for {사용자} from {IP} port {포트} ssh2"를 넣는다. 정답 줄에는 **이웃한 줄의 syslog 머리("Mon DD HH:MM:SS host ")**를 붙인다. IP는 **RFC 5737 문서용 대역**(192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24)에서만 고르고, 로그에 이미 있는 사용자 이름·IP는 건너뛴다. 질문: "From which IP address did {사용자} log in with a public key?"

## 10. 실험 전 점검 (설계 6-5)
- **대체 경고 확인**: `dry-run --capture-fallback`으로 이 빌드의 실제 대체 경고 줄을 잡고, 그 줄에 맞게 `FALLBACK_RE`를 좁힌 뒤 본 실험을 한다 (실험 전 변경으로 기록).
- **베끼기 능력 확인** (`copy-check`): C1, f16-f16, 길이 2,048, S1·S2·S3·S3c × 위치 5 × 반복 5 = 100회. 종류마다 25회 중 **24회 이상** 정답이면 통과. **S3가 통과하지 못하면 본 실험 전에 멈추고 해시 길이를 다시 정한다** (그 결정과 이유를 변경 기록에 적음).
- **기준선 먼저**: C1 f16-f16 S1~S3를 먼저 돌려 모델 자체의 절벽 위치를 확인한다 (단계 1의 첫 조건).

## 변경 기록
| 날짜 | 커밋 | 바꾼 것 | 이유 |
| --- | --- | --- | --- |
| 2026-11-13 | (이 파일을 추가한 커밋) | 최초 등록 | — |
| 2026-11-13 | (Task 9 수정 1회차 커밋, 서버 실행 전) | 확증 검정을 H2·H3·H4 3개로 (H1은 절벽 정의로 판정·기술, 검정 없음; H2는 S1·S2·S3 합산 600쌍). 데이터 처리: 메모리 부족 칸 규칙(유효 기록 없음 + 어느 줄이든 `oom_lengths`), `error`·`oom` 줄로 조건을 빼지 않음, `kv_mismatch`는 새 `--run-id`로 다시 잼, 시도별 `ctx` 표시, `job_meta.json`. 25쌍 검정력 문장 고침(가려낼 수 있는 최소 차이 24%p), GPU 함께 사용이 메모리 부족 결과도 바꿀 수 있음을 추가 | 확증 검정은 사용자 결정. 나머지는 실행 순서서대로 이어서 실행할 때 조건이 통째로 빠지거나 버전이 섞일 수 있다는 검토 지적 반영 |
