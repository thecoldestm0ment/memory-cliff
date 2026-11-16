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

- **확증용**: C1(Llama 4비트 가중치)의 H2·H3·H4. 검정 3개, Holm 보정(평가할 수 있는 검정끼리, 4-1), 유의수준 α = 0.05.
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
- **메모리 곡선의 점** (설계 6-4, 12-B): GPU 한 장(V100 16 GB)에서 조합 × KV 조건 × 서버 최대 길이(ctx)마다 서버를 따로 띄운다. ctx는 실험의 서버 최대 길이 단계 8개다 (문서 길이 + 2,048: 4,096 · 6,144 · 10,240 · 18,432 · 34,816 · 67,584 · 100,352 · 131,072).
- **실제 긴 요청 1회**: 서버가 뜬 점(`status == "ok"`)마다 그 길이의 실제 과제 하나를 처리한다. 과제는 S1, 문서 길이 = ctx − 2,048, 위치 0.5, 반복 0이다 (`n_predict 8`, `temperature 0`, `cache_prompt false`). 처리하는 동안 그 GPU의 사용량을 0.2초 간격으로 기록한다. 그 기록의 최대치와 요청 직후 한 번 읽은 값 중 큰 값이 그 점의 **최대 사용량 `peak_mib`**다. 기록에 그 GPU의 줄이 하나도 없으면 직후 값을 쓴다. 서버가 뜬 직후 짧은 요청 뒤에 읽은 값 `loaded_mib`는 표에만 보인다.
- **긴 요청의 결과 `long_status`**: 응답이 잘리지 않았고 읽은 토큰 수가 과제의 토큰 수와 ±2 넘게 다르지 않으면 `ok` (시도와 같은 확인, 6절). 요청이 실패했는데 그 뒤 서버 로그에 메모리 부족 문구가 있으면 `oom`이다. 메모리 부족이 아닌 CUDA 오류 줄(예: 잘못된 메모리 접근)이 있으면 `error`이다. 그런 줄 없이 서버가 죽었으면 `oom`으로 본다 (서버가 갑자기 멈추면 로그의 마지막 줄이 남지 않을 수 있음). 이 점은 "서버는 뜨지만 그 길이 문서를 처리하지 못함"으로 따로 목록에 보인다 (`long_oom`). 응답은 왔지만 로그의 K/V 형식 확인이 어긋나면 `kv_mismatch`이고, 6절의 `kv_mismatch` 점과 같이 그 조건의 곡선 전체를 뺀다. 그 밖은 `error`. 점의 `status`(서버 띄우기 결과)는 바꾸지 않는다.
- **맞춤에 쓰는 점**: `status == "ok"`이고 `long_status == "ok"`인 점만 쓴다. 조합·KV 조건별로, 사용량 `peak_mib − idle_mib`를 ctx에 대해 **최소제곱 직선**으로 맞춘다.
- GPU 크기 G (8, 12, 24 GiB)와 화면·운영체제 여유 r에 대해, 직선이 (G − r) × 1024 MiB에 닿는 ctx를 1,024 단위로 내리고 0 ~ 131,072로 자른다. **여유 r = 1.0 GiB**, 0.5 ~ 1.5 GiB 범위도 함께 보인다.
- **외삽**: 이렇게 구한 ctx가 맞춤에 쓴 점들의 ctx 범위(가장 작은 ctx ~ 가장 큰 ctx) 밖이면 **"외삽"**으로 표시한다 (`extrapolated: true`, 화면에는 "외삽 / extrapolated"). 들어가는 길이 표와 H5 표의 행마다 표시한다. 16 GB 한 장으로 잰 범위 밖이므로 24 GiB 값은 대개 외삽이다.
- **들어가는 문서 길이 = 그 ctx − 2,048** (질문·답 자리, 설계 6-2의 129,024 = 131,072 − 2,048과 같은 규칙).
- 모델 전체를 GPU에 올리는 경우만 센다. 모든 들어가는 길이는 "계산" 값으로 표시한다 (실측과 섞지 않음).

### 3-6. H6 비율
- 같은 조합·같은 ctx에서: H6 비율 = (f16-f16 대비 실제 절감 MiB) ÷ (KV 캐시 이론 절감 MiB).
  - 실제 절감 = (f16-f16의 `peak_mib − idle_mib`) − (그 조건의 `peak_mib − idle_mib`). 3-5와 같은 기준, 곧 실제 긴 요청 중 최대 사용량이다.
  - 이론 절감 = f16-f16의 KV 캐시 MiB × (1 − 이론 비율). 이론 비율: q8_0 = 8.5/16, q4_0 = 4.5/16, f16 = 1. K·V가 다른 조합은 K와 V 비율의 평균 (K·V가 반씩).
- 3-5의 맞춤에 쓰는 점(`status == "ok"`이고 `long_status == "ok"`)만 쓴다. 비율 < 1 이면 H6 지지. 판정은 두 조건 모두 그런 점이 있는 **가장 큰 ctx**에서 하고, 다른 ctx의 값은 표로 함께 보인다.
- 속도: 조건별 문서 읽기 속도(`prompt_per_second`)·답 생성 속도(`predicted_per_second`)의 중앙값을 f16-f16과 나란히 기술한다.

## 4. 검정과 분석 계획 (설계 6-8)
### 4-1. 확증 검정 3개 (C1, Holm, α = 0.05)
모든 검정은 같은 문서·같은 정답으로 짝지은 맥니마 정확 검정(양측)이다. b = A만 성공, c = B만 성공인 쌍의 수, p = `binomtest(b, b + c, 0.5)`의 양측 p값 (b + c = 0이면 p = 1). 두 조건 중 하나라도 무효이거나 메모리 부족인 쌍은 뺀다. 가설은 **Holm 보정 p < 0.05이고 차이가 가설 방향일 때** 지지된다. 평가할 수 있는 검정(아래 "평가 불가")의 p값을 함께 Holm 보정한다 (3개 모두 평가할 수 있으면 3개).

| | 비교 | 쌍 |
| --- | --- | --- |
| H2 | C1 q4_0-q4_0 대 f16-f16, S1·S2·S3를 합쳐 같은 (시나리오, 길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: q4_0-q4_0의 성공이 적다 | 600쌍 |
| H3 | C1 q4_0-q4_0: S3c 대 S3, 같은 (길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: S3c의 성공이 많다 | 200쌍 |
| H4 | C1 S3: q4_0-f16 (K만) 대 f16-q4_0 (V만), 같은 (길이, 위치, 반복)끼리, 모든 길이 합산. 가설 방향: K만의 성공이 적다 | 200쌍 |

- **평가 불가**: 짝지은 쌍이 0개이거나 등록된 쌍 수(H2 600, H3 200, H4 200)의 **절반 미만**이면 그 검정은 판정하지 않고 "평가 불가"(`evaluable: false`, 화면에는 "평가 불가 / not evaluable")로 보고한다 (메모리 부족·무효 시도·`kv_mismatch`로 쌍이 빠진 경우 등). "지지되지 않음"으로 쓰지 않는다. Holm 보정은 평가할 수 있는 검정끼리만 하고, 결과 요약에 3개 중 몇 개를 평가할 수 있었는지 적는다.
- **H1은 검정하지 않는다.** C1의 KV 조건 × 시나리오마다 길이별 성공률 곡선에서 3-3의 절벽(이웃한 두 길이 사이 50%p 이상 하락)이 있는지로 판정하고, 절벽이 있는 곡선과 그 위치(두 길이, 비율), 위치별 색칠 지도를 기술한다. 하나라도 절벽이 있으면 "작은 모델에서도 절벽이 관찰됨", 모두 서서히 떨어지거나 떨어지지 않으면 그대로 보고한다.
- H2의 시나리오별(S1, S2, S3 각각 200쌍) 결과는 탐색으로 함께 보고한다.
- H4를 S3로 정한 이유: 지현(보안 담당)이 실제로 묻는 "한 글자도 틀리면 안 되는" 값이고, 설계가 압축 영향이 가장 먼저 보일 것으로 본 종류다. 같은 비교의 S1·S2 결과는 탐색으로 함께 보고한다.
- H3의 순서(해시 < 숫자 < 문장)는 S1·S2·S3의 믿을 수 있는 길이와 짝지은 비교(S3 대 S2, S2 대 S1)로 탐색 보고한다.
- H2의 8비트(q8_0-q8_0 대 f16-f16) 비교는 탐색이다. 차이가 가려지지 않으면 "공식 안내와 어긋나는 증거를 찾지 못함"으로 쓴다.
- H4의 실패 모양: K만·V만 조건의 S3 실패(정답이 아닌 시도) 중 `refusal`("못 찾음")과 `partial`("몇 글자 틀림")의 비율, 글자별 일치율(`char_match`)을 Wilson 95% 신뢰구간과 함께 기술한다. 검정은 위의 합산 성공률로만 한다. 같은 조건의 S1·S2 실패 모양은 탐색이다.

### 4-2. 효과 크기와 탐색 분석
- **효과 크기**: p값만이 아니라 성공률 차이 (b − c) / n와 그 95% 신뢰구간을 함께 보고한다. 신뢰구간은 짝지은 비율 차이에 대한 Agresti–Min 방법(2×2 표의 네 칸에 0.5씩 더한 뒤 Wald 구간)이다. H2의 효과 크기는 S1·S2·S3를 합친 이 차이다. 시나리오별 믿을 수 있는 길이의 비율(예: 128K → 32K = 4배 감소)도 함께 적되, 탐색으로 표시한다.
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

**알려진 한계** (규칙은 바꾸지 않고, 결과를 해석할 때 함께 적는다):
- **S1 포함 판정**: 정규화한 출력에 정답이 부분 문자열로 들어 있는지만 본다. 부정문("not smoked paprika")이나 후보를 여럿 늘어놓은 답도 정답이 된다.
- **S1 거부 표현**: 거부 표현도 부분 문자열로 찾는다. 틀린 답 안에 "unknown" 같은 표현이 섞여 있으면 값을 냈어도 `refusal`이 된다.
- **S3c 일치율**: 최장 공통 단어 부분열은 이어지지 않아도 되므로, 길게 늘어놓은 문장은 정답 단어가 흩어져 있기만 해도 일치율이 높게 나와 `partial`이 될 수 있다.
- **S3c 거부**: S3c는 거부 표현을 보지 않는다. "못 찾았다"는 답이 정답의 단어(예: 마을 이름)를 되풀이하면 `refusal`이 아니라 값을 낸 것으로 보아 `wrong_value`(정답 단어를 많이 되풀이하면 `partial`)가 된다.
- **S2·S4 숫자 합치기**: 한 글자 구분자로 이어진 이웃 숫자까지 합칠 수 있다. 합친 자릿수가 5~9자리 안이면 다른 숫자가 정답에 붙은 채로 뽑혀 오답이 된다 (예: "12 481-7305" → "124817305").
- **S3 긴 16진 덩어리**: 정답 32자를 포함한 더 긴 16진 덩어리(32자 초과)를 내면 정확히 32자인 덩어리가 없어 그 덩어리 전체가 뽑히고 `partial`(오답)이 된다. 정답 글자는 모두 들어 있지만 일치율은 1 − (덧붙은 글자 수 ÷ 32)이다 (예: 8자가 더 붙으면 0.75).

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
- **K/V 불일치 (`kv_mismatch`)**: 상태 줄이 `kv_mismatch`인 조건(요청한 K/V 형식과 로그의 형식이 다르거나 대체 경고가 나온 조건)은 **그 줄이 있는 결과 폴더(`phase<N>`, `rerun`)의 그 조건 기록과 상태 줄만** 그 실행(`--run-id`)에서 뺀다. 단위는 (조합, KV 조건, 결과 폴더)이고, 같은 실행의 다른 결과 폴더에 있는 같은 조건의 기록은 그대로 쓴다 (예: 마지막 재현성 단계 `rerun`의 `kv_mismatch`는 `phase1`의 기록을 빼지 않는다). 빌드를 고친 뒤 **새 `--run-id`로 다시 잰 실행**(같은 과제: `job_meta.json`의 과제 파일 sha256이 같아야 함)이 있으면, 그 조건의 **같은 결과 폴더**만 그 실행의 결과로 바꾼다 (다시 잰 실행이 여럿이면 마지막 것). 다시 잰 실행에서는 원래 실행에서 `kv_mismatch`였던 (조합, KV 조건, 결과 폴더)만 가져오고, 그 밖의 데이터(다른 조건, 같은 조건의 다른 결과 폴더)는 쓰지 않고 목록으로만 보고한다. 바꾸는 결과 폴더에 원래 결과 폴더가 그 조건에 가졌던 시나리오(기록이 있던 시나리오와 그 단계의 시나리오)가 하나라도 없으면 분석은 오류로 멈춘다 (덜 끝난 재측정이 시나리오를 몰래 빠뜨리지 않게). 실험 명령은 다른 결과 폴더에 같은 조건의 `kv_mismatch`가 있으면 경고만 하고 실행한다. 다시 잰 사실과 이유는 변경 기록과 결과 보고에 적는다.
- **그 밖의 상태 줄은 조건을 빼지 않는다**: 같은 조건에 `error`·`oom` 줄이 나중에 붙어도(이어서 실행하다 서버가 잠시 안 켜진 경우 등) 그 조건의 유효한 기록은 모두 쓴다. `error`·`oom` 줄은 이유와 함께 보고한다.
- **메모리 부족 칸**: (조합, KV 조건, 길이) 칸은 **그 길이에 유효한 기록이 하나도 없고, 그 길이가 그 조건의 어느 상태 줄이든 `oom_lengths`에 있을 때** "메모리 부족"으로 표시한다. 그 길이에서는 상대 기준·H2 판정을 하지 않는다. "압축 없이는 못 넣는다"는 것 자체를 결과로 보인다. 유효한 기록이 일부만 있는 길이는 그 기록으로 성공률을 내고 실제 n을 함께 적는다.
- **줄인 서버 최대 길이**: 각 시도 기록에는 그 시도를 처리한 서버의 최대 길이 `ctx`가 있다. `ctx` < 131,072인 시도는 "줄인 서버 최대 길이에서 잰 시도"(서버 최대 길이 고정에서 벗어남)로 결과 표에 표시한다.
- **GPU 함께 사용**: `shared_gpu = true`인 조건은 표시한다. 정확도는 그대로 쓴다(계산 결과는 다른 프로세스와 무관). 그 조건의 속도·메모리 값과 **메모리 부족 결과(`ctx_used`, `oom_lengths`)**는 다른 프로세스 때문에 달라졌을 수 있으므로 따로 표시한다. `nvidia-smi`가 없거나 실패해 확인할 수 없으면 `shared_gpu`는 `null`이고, "혼자 사용"이 아니라 **"알 수 없음"**으로 보고한다 (여러 줄·여러 점을 합칠 때는 하나라도 `true`면 `true`, 아니면 하나라도 `null`이면 `null`).
- **메모리 곡선의 GPU 함께 사용**: `memory-curve`는 점마다 측정 직전에 다른 GPU 프로세스를 확인해 그 점의 `shared_gpu`로 기록하고, 곡선 전후의 다른 GPU 프로세스 목록과 `--allow-shared` 여부를 `memory/job_meta_<조합>.json`에 남긴다. 함께 사용한 점이 하나라도 들어간 들어가는 길이(H5 포함)와 H6 비율은 요약에 `shared_gpu: true`로 표시한다.
- **버전 묶음**: 결과 폴더(`phase<N>`, `dry_run`, `dry_run_<조합>`, `copy_check`, `rerun`)마다 처음 시작할 때 `job_meta.json`에 과제 파일 sha256, 저장소 커밋과 수정 여부, `llama-server --version`, 빌드 옵션, 모델 파일, 환경 변수(7절)를 기록하고, 이어서 실행할 때 하나라도 다르면 실행을 거부한다 (한 폴더에 여러 버전이 섞이지 않게). 분석은 모든 단계가 같은 과제 sha256과 등록된 커밋으로 실행됐는지 확인하고, 다르면 표시한다. `check`는 실행할 때마다 `env-<UTC 시각>.json`을 새로 남긴다.
- **메모리 곡선**은 3-5의 맞춤에 쓰는 점, 곧 `status == "ok"`이고 `long_status == "ok"`인 점만 쓰고, 사용량은 `peak_mib − idle_mib`이다. 나머지 점은 뺀 점 목록으로 보인다. 그중 서버는 떴지만 긴 요청에서 메모리가 모자란 점(`long_oom`)은 따로 보인다. 메모리 곡선도 위의 `kv_mismatch` 규칙을 따르되, 단위는 그 실행의 `memory/` 폴더의 (조합, KV 조건)이다: 곡선에 `kv_mismatch` 점(서버를 띄울 때의 `status` 또는 긴 요청 뒤의 `long_status`)이 있거나 **같은 실행의 어느 결과 폴더든 그 조건의 상태 줄이 `kv_mismatch`이면** 그 실행의 그 조건 곡선 전체를 뺀다. 다시 잰 실행의 `memory/` 곡선은 그렇게 뺀 조건만 바꾸며, 원래 실행에 그 조건의 점이 하나도 없어도(상태 줄로만 알려진 경우) 바꾼다. 분석은 `memory/<조합>.jsonl`(C1·C2·C3)과 `memory/job_meta_<조합>.json`만 읽는다 (중간에 멈춰 옮겨 둔 곡선 등 다른 파일·하위 폴더는 읽지 않음).

## 7. 고정 조건 (설계 6-3)
- **llama.cpp**: 태그 **b12342** (`memcliff/LLAMA_CPP_VERSION`). CUDA 빌드 옵션 `-DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA_QUANTS="f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0"` (`scripts/build_llamacpp.sh`). 빌드 옵션·버전·모델 파일 sha256·GPU·드라이버는 `results/<run_id>/env-<UTC 시각>.json`(최신본은 `env.json`)에, 각 결과 폴더의 버전은 `job_meta.json`에 기록한다.
- **서버**: `-c 131072`(메모리 부족일 때만 한 단계씩 줄임: 131,072 → 100,352 → 67,584 → 34,816 → 18,432 → 10,240 → 6,144 → 4,096, 각 길이 + 2,048), `-fa on`, `--parallel 1`, `-ngl 999`(모델 전체 GPU), `-ctk`·`-ctv` = 조건의 K·V 형식, 그리고 `--help`에 있으면 `--cache-ram 0`, `--no-context-shift`, `--no-cache-prompt`, `-fit off`(메모리에 맞춰 설정을 몰래 바꾸지 않게), `-lv 4`(KV 캐시 줄을 로그에 남기게).
- **요청**: 한 번에 하나, `temperature 0`, `top_k 1`, `seed 20261208`, `n_predict 64`, `n_probs 2`, `cache_prompt false`.
- **프롬프트**: 각 모델의 채팅 템플릿(`/apply-template`)으로 감싼 `문서 + "\n\n" + 질문 + " Answer with the exact value only."`. 질문 문구는 시나리오마다 하나로 고정. 프롬프트 토큰 수는 목표 길이 ±16 토큰.
- **점검**: 요청마다 잘림 여부와 읽은 토큰 수 확인. 서버 시작 직후, 첫 응답 직후(대체 경고는 첫 커널 실행 때 나옴), 조건 끝에 로그의 K/V 형식과 대체 경고를 확인하고, 어긋나면 그 조건을 `kv_mismatch`로 멈춘다. 서버 시작 직후 로그의 슬롯 컨텍스트(`n_ctx_slot`)가 요청한 서버 최대 길이보다 작으면(llama.cpp는 예를 들어 모델의 학습 컨텍스트에 맞춰 경고만 남기고 줄인다) 그 조건을 `error`("n_ctx mismatch")로 멈춘다. 서버 로그의 계산 버퍼는 GPU(장치)와 호스트(`CUDA_Host`·`CPU`)를 따로 기록하고, GPU 계산 메모리로는 장치 쪽만 쓴다.
- **환경 변수**: llama-server는 `LLAMA_ARG_*` 변수를 모두 뺀 환경으로 실행한다 (llama.cpp는 이 변수를 명령행 설정의 기본값으로 읽으므로, 남아 있으면 설정이 몰래 바뀐다). `LLAMA_*`·`GGML_*`·`CUDA_*` 변수는 이름과 값을 `env-*.json`과 모든 `job_meta.json`에 기록하고, 결과 폴더를 이어서 실행할 때 비교한다. `GGML_CUDA_ENABLE_UNIFIED_MEMORY`가 비어 있지 않고 "0"도 아니면 `check`·`run`·`dry-run`·`copy-check`·`rerun-subset`·`memory-curve`는 실행을 거부한다 (GPU 메모리가 모자랄 때 시스템 RAM으로 넘쳐, 메모리 부족과 메모리 값이 달라지므로).
- 측정 중 GPU 혼자 사용 (다른 프로세스는 기록). GPU가 여러 개 보이면 `CUDA_VISIBLE_DEVICES`로 하나만 쓴다 (없으면 `check`가 실패). CUDA 빌드에서 `nvidia-smi`가 없으면 `check`가 실패한다.

## 8. 변수 (설계 6-7)
- **독립 변수**: KV 압축 (6조건), 문서 길이 (8단계), 숨긴 위치 (5곳), 숨기는 것 종류 (S1·S2·S3·S3c, 추가로 S4·S6), 모델 (Llama-3.1-8B, Gemma 3 12B), 가중치 압축 (Q4_K_M, Q8_0; Llama만), 문서 종류 (에세이, 닮은꼴 이름-값, 실제 로그).
- **종속 변수**: 성공 여부, 성공률(+Wilson 95%), 믿을 수 있는 길이, 절벽, 압축 영향 시작 길이, 글자별 일치율, 실패 모양, 정답 토큰 확률(1·2등), 메모리(KV 캐시·계산 버퍼(GPU·호스트 따로)·전체), 들어가는 길이(계산), 속도(읽기·생성).
- **통제 변수**: 7절의 고정 조건, 같은 판 원칙, 고정 질문 문구.

## 9. 숨기는 것과 문서 (실험 전에 고정)
- **같은 판 원칙**: 숨기는 것은 (시나리오, 위치 번호, 반복 번호)로만 정해지고 길이·조건과 무관하다. 과제 파일은 모델마다 한 번 만들고(`gen-tasks`, 그 모델의 토크나이저로 길이를 잼) 모든 KV 조건에서 그대로 쓴다. 파일별 sha256은 `tasks/<model_id>/manifest.json`.
- **문서 재료**: Paul Graham 에세이 49편 (github.com/gkamradt/needle-in-a-haystack, 커밋 `021385d68d3202e37893e9d3cd29011c569abe30`의 `needlehaystack/PaulGrahamEssays`, `scripts/fetch_data.sh`가 내용 sha256을 확인). 반복 번호마다 다른 에세이에서 시작한다.
- **S1**: "The secret ingredient in {사람}'s {요리} is {재료}." / "What is the secret ingredient in {사람}'s {요리}?"
- **S2**: "The access code for the {장소} is {7자리 숫자}." / "What is the access code for the {장소}?"
- **S3**: "The checksum of {파일 이름} is {소문자 16진 32자}." / "What is the checksum of {파일 이름}?"
- **S3c**: "The motto of the {마을} {활동} Club is "{구절}"." — 구절은 문법 규칙(빈칸 채우기)으로 만든 자연스러운 영어 구절이고, **그 모델 토크나이저로 잰 토큰 수가 같은 (위치, 반복)의 S3 해시 토큰 수와 같다**. 유명한 문장은 쓰지 않는다.
- **S4 닮은꼴**: 에세이 사이에 "The access code for server-NNNN is DDDDDDD." 형식의 문장을 본문 토큰 256개마다 하나, **max(4, 본문 토큰 수 // 256)개** 고르게(깊이 (i + 0.5)/n) 넣고, 같은 형식의 정답 문장을 정해진 위치에 넣는다. 서버 이름은 서로·정답과 다르고, 값도 서로·정답과 다르다.
- **S6 로그**: 공개 OpenSSH 로그(기본: Loghub "SSH", `data/logs/openssh.log`의 앞 20,000줄)를 반복마다 로그의 다른 부분에서 시작해 이어 붙이고(반복 번호 r은 r × 줄 수 ÷ 5번째 줄부터, 앞 20,000줄이면 0·4,000·8,000·12,000·16,000번째 줄부터; 끝에 닿으면 처음으로), 정답 줄 "sshd[PID]: Accepted publickey for {사용자} from {IP} port {포트} ssh2"를 넣는다. 정답 줄에는 **이웃한 줄의 syslog 머리("Mon DD HH:MM:SS host ")**를 붙인다. IP는 **RFC 5737 문서용 대역**(192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24)에서만 고르고, 로그에 이미 있는 사용자 이름·IP는 건너뛴다. 질문: "From which IP address did {사용자} log in with a public key?"

## 10. 실험 전 점검 (설계 6-5)
- **대체 경고 확인**: `dry-run --capture-fallback`으로 이 빌드의 실제 대체 경고 줄을 잡고, 그 줄에 맞게 `FALLBACK_RE`를 좁힌 뒤 본 실험을 한다 (실험 전 변경으로 기록). `dry-run`은 C1에 이어 C3(Gemma: iSWA 로그, head-dim 256 FlashAttention 커널)과 C2(Llama Q8_0)로도 한 번씩 돌린다 (`--combo`, 결과 폴더 `dry_run_<조합>`; 대체 경고 잡기는 C1에서 한 번만).
- **베끼기 능력 확인** (`copy-check`): C1, f16-f16, 길이 2,048, S1·S2·S3·S3c × 위치 5 × 반복 5 = 100회. 종류마다 25회 중 **24회 이상** 정답이면 통과. **S3가 통과하지 못하면 본 실험 전에 멈추고 해시 길이를 다시 정한다** (그 결정과 이유를 변경 기록에 적음).
- **기준선 먼저**: C1 f16-f16 S1~S3를 먼저 돌려 모델 자체의 절벽 위치를 확인한다 (단계 1의 첫 조건).

## 변경 기록
| 날짜 | 커밋 | 바꾼 것 | 이유 |
| --- | --- | --- | --- |
| 2026-11-13 | (이 파일을 추가한 커밋) | 최초 등록 | — |
| 2026-11-13 | (Task 9 수정 1회차 커밋, 서버 실행 전) | 확증 검정을 H2·H3·H4 3개로 (H1은 절벽 정의로 판정·기술, 검정 없음; H2는 S1·S2·S3 합산 600쌍). 데이터 처리: 메모리 부족 칸 규칙(유효 기록 없음 + 어느 줄이든 `oom_lengths`), `error`·`oom` 줄로 조건을 빼지 않음, `kv_mismatch`는 새 `--run-id`로 다시 잼, 시도별 `ctx` 표시, `job_meta.json`. 25쌍 검정력 문장 고침(가려낼 수 있는 최소 차이 24%p), GPU 함께 사용이 메모리 부족 결과도 바꿀 수 있음을 추가 | 확증 검정은 사용자 결정. 나머지는 실행 순서대로 이어서 실행할 때 조건이 통째로 빠지거나 버전이 섞일 수 있다는 검토 지적 반영 |
| 2026-11-13 | (최종 검토 수정 커밋, 서버 실행 전) | 6절 `kv_mismatch`의 단위를 (조합, KV 조건, 결과 폴더)로 좁힘: 다시 잰 실행에서는 그 단위만 가져오고, 바꾸는 결과 폴더에 시나리오가 빠지면 분석 오류. 메모리 곡선도 같은 규칙(같은 실행의 상태 줄 `kv_mismatch` 포함, 상태 줄로만 알려진 조건도 바꿈), `memory/<조합>.jsonl`만 읽음. 4-1 확증 검정의 "평가 불가"(쌍 0개 또는 등록 쌍의 절반 미만, Holm은 평가할 수 있는 검정끼리). 4-1·4-2 탐색 표시: K만·V만의 S1·S2 실패 모양, 시나리오별 믿을 수 있는 길이 비율. 5절 채점 규칙의 알려진 한계 명시(규칙은 그대로). 6·7절: `shared_gpu`의 "알 수 없음"(`null`), 메모리 곡선 점별 `shared_gpu`와 그 점에서 나온 값 표시, 환경 변수 규칙(`LLAMA_ARG_*` 제거, `LLAMA_*`·`GGML_*`·`CUDA_*` 기록·비교, 통합 메모리 거부), 슬롯 컨텍스트 확인("n_ctx mismatch"), 계산 버퍼를 GPU·호스트로 나눔, GPU 하나만 사용. 9절 S6 반복마다 시작 줄을 로그 전체에 고르게(r × 줄 수 ÷ 5). 10절 `dry-run`을 C3·C2로도. 오타 수정 | 최종 검토 지적 반영: 마지막 재현성 단계의 `kv_mismatch` 하나가 단계 1~6 데이터를 지우거나, 한 단계만 다시 잰 실행이 다른 단계의 시나리오를 몰래 빠뜨릴 수 있었음. 쌍이 거의 없는 확증 검정이 "지지되지 않음"으로 보고될 수 있었음. 나머지는 첫 서버 실행 전에 측정 조건을 고정하고 기록을 남기기 위함. 아직 서버에서 실행하지 않았음 |
