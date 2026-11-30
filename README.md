# 기억 절벽 (Memory Cliff)

**작은 GPU에서 KV 캐시를 압축하면, 긴 문서 속 정보를 어디서부터 놓칠까?**

> 들어간다고 기억하는 건 아니다.

**English summary.** Memory Cliff measures how llama.cpp KV-cache quantization (f16, q8_0, q4_0 and K/V mixes) affects needle retrieval in 2K–129K-token documents on small GPUs. We ran 14,200 valid trials on four models (Llama 3.1 8B and 3.2 3B, Gemma 3 12B and 4B). Post-hoc runs added a positive control (Qwen2.5-7B) and needles in real security logs. On a 12 GB GPU, 4-bit KV fits documents at least 2.7× longer. On synthetic tasks its accuracy cost was small. For Llama 3.1 8B there was no difference up to 128K (pre-registered). For Gemma 3 12B on sentence needles it was −4.5 pp, replicated on three independent task sets (post-hoc). On real logs the cost depended on the model (post-hoc). The large drops came from document length, the choice of model and look-alike lines, not from compression. This repository holds the measurement harness, the pre-registered and post-hoc analysis plans, the figure script, and an answer checker with an offline demo page.

---

## 한눈에 보기

| 질문 | 답 |
| --- | --- |
| 압축이 필요한가? | **필요하다.** 12 GB GPU에서 4비트 KV를 쓰면 들어가는 문서가 2.7배 이상 길어진다. Llama 3.1 8B는 47K → 129K 이상 |
| 압축하면 잊는가? | **합성 과제에서는 거의 그렇지 않다.** Llama 3.1 8B는 128K까지 압축 없음과 차이 0.0%p(600쌍, 사전 등록). 미리 정한 기준의 "절벽"은 없었다. Gemma 3 12B 문장 검색은 −4.5%p(독립 과제 세트 3개에서 재현, 사후) |
| 그럼 무엇이 정답률을 깎나? | **길이, 모델, 비슷한 정보.** 129K 문장 검색 정답률이 압축 없이도 모델에 따라 80%에서 4%까지 벌어진다. 비슷한 형식의 줄이 여러 개인 문서에서는 오답의 89~100%가 "모른다"가 아니라 다른 줄의 값이었다 |
| 실제 보안 로그에서는? (사후) | **모델에 따라 갈린다.** Gemma 3 12B는 4비트에서 Sysmon 해시 −9.5%p, OpenSSH IP −4.5%p. K만 8비트로 올린 K8V4가 손해 대부분을 되돌린다(KV 메모리는 f16의 41%). Llama 3.1 8B는 손해가 검출되지 않았다(−1.5%p, 95% 구간 −6.0~+3.0) |
| 측정 도구는 믿을 만한가? | 양성 대조군 Qwen2.5-7B는 K를 4비트로 두자 정답률이 99.5%에서 0%로 떨어졌다. 큰 효과는 잡는다. 같은 조건을 다시 돌려도 출력이 글자까지 같았다(120/120) |

"사후"는 등록 실험 결과를 본 뒤 계획을 먼저 커밋하고 돌린 탐색 결과다([연구 방식](#연구-방식)).

![그림 1. KV 캐시 압축과 GPU 메모리](docs/figures/fig1_memory.png)

**그림 1. 압축하면 얼마나 더 들어가나.** (a) 서버 최대 길이에 따른 GPU 메모리 사용량으로, V100 한 장에서 실측했다. 가로선은 12 GB GPU에서 여유 1 GiB를 뺀 한도다. ×는 메모리 부족으로 서버가 켜지지 않은 지점이다. (b) 측정한 곡선으로 계산한, 12 GB GPU에 들어가는 문서 길이다. 129K는 실험한 최대 길이라서 "129K 이상"으로 읽는다.

![그림 2. 모델과 과제마다 본 4비트 압축의 정답률 차이](docs/figures/fig3_effects.png)

**그림 2. 4비트 압축의 정답률 손해는 작다.** 모델과 과제마다 4비트 − 압축 없음(%p)을 보였다. 아래 숫자는 칸 부트스트랩 95% 구간이다. 빨간색일수록 4비트가 손해이고, *와 굵은 테두리는 보정 뒤에도 유의한 칸이다. Gemma 3 12B 문장 칸은 독립 과제 세트 3개를 합친 값이다(사후). Llama 3.1 8B 칸은 등록 실험의 탐색 비교(보정 없음)다. 실제 Sysmon 해시(S8)는 이 그림에 없다(Gemma 3 12B −9.5%p, 사후).

`scripts/make_figures.py`가 이 두 장을 포함한 결과 그림 10장을 다시 그린다.

## 왜 재는가

보안 로그에는 내부 IP, 계정, 파일 해시가 들어 있어 외부 AI 서비스로 보내기 어렵다. 그래서 작은 GPU에서 로컬 LLM을 돌리는 경우가 많다. 긴 로그를 한 번에 넣으려면 모델의 작업 메모리인 KV 캐시를 압축해야 한다. 그렇게 받은 답을 믿어도 될까?

선행 연구는 큰 GPU와 논문용 압축 방식에서 "4비트 KV는 바늘 하나 찾기에서 거의 손실이 없다"고 보고했다. 70B 모델에서는 "압축이 검색 절벽을 앞당긴다"는 반대 보고도 있다. 이 저장소는 작은 GPU 사용자가 실제로 쓰는 조건(llama.cpp, GGUF 4비트 가중치, 기본 설정)으로 좁혀 129K 토큰까지 쟀다.

## 무엇을 쟀나

| 항목 | 내용 |
| --- | --- |
| 엔진 | llama.cpp b12342(커밋 `0fb8f15`). FlashAttention의 K/V 양자화 조합 6개를 넣어 빌드. 양자화 KV에는 하다마드 회전이 기본으로 적용된다 |
| 모델 | Llama 3.1 8B Instruct(Q4_K_M, Q8_0), Gemma 3 12B IT, Llama 3.2 3B Instruct(사후), Gemma 3 4B IT(사후), Qwen2.5-7B Instruct(사후, 양성 대조군). 따로 적지 않은 가중치는 Q4_K_M |
| KV 설정 (K-V) | f16-f16(압축 없음), q8_0-q8_0, q4_0-q4_0, q4_0-f16(K만 4비트), f16-q4_0(V만 4비트), q8_0-q4_0(K8V4) |
| 문서 길이 | 2K, 4K, 8K, 16K, 32K, 64K, 96K, 129K 토큰 |
| 바늘 위치·반복 | 문서의 0·25·50·75·100% 지점 × 5번. 한 조건에 200회 |
| 과제 | S1 문장, S2 7자리 숫자, S3 32자리 해시, S3c 길이를 맞춘 구절(S3의 대조군), S6 실제 OpenSSH 로그 속 IP, S7 비슷한 줄 8개 중 질문한 키의 값, S7h S7의 해시판(사후), S8 실제 Sysmon 로그 속 SHA256(사후) |
| 하드웨어 | Tesla V100 16 GB × 4, IBM POWER 서버. 관리자 권한 없이 conda로 환경 구성. 정확도는 GPU 2장 한 쌍, 메모리는 한 장으로 측정 |
| 고정한 것 | 탐욕적 디코딩, 요청은 한 번에 하나, 프롬프트 캐시 끔, 모델 전체를 GPU에 올림 |

## 연구 방식

- **사전 등록.** Llama 3.1 8B에 대한 가설 3개와 분석 방법을 실험 전에 고정했다(`docs/preregistration.md`, 커밋 `adb6cb3`, 2026-11-13). 세 가설은 H2 "4비트가 성공률을 낮춘다", H3 "4비트가 해시를 구절보다 더 해친다", H4 "K와 V는 다르게 망가진다"이며, 셋 다 지지되지 않았다. 검정은 칸(위치 × 반복) 25개 단위의 정확 부호 뒤집기 검정이고, Holm 방법으로 보정했다.
- **사후 탐색 1~6차.** 결과를 본 뒤 떠올린 질문은 실행 전에 계획을 커밋했다(`docs/posthoc_plan.md`). 보정은 차수마다 따로 했다.
- **확인 도우미의 기준값**은 등록 실험 데이터로만 정했다. 그리고 사후 데이터를 보기 전에 코드를 고정했다(태그 `verifier-frozen`).

## 12 GB GPU 사용 가이드

V100에서 llama.cpp b12342로 잰 값을 바탕으로 한다.

| 모델 | 권장 |
| --- | --- |
| Llama 3.1 8B | 4비트 KV를 써도 된다. 긴 실제 로그는 32K 이하로 나눠 넣는다 |
| Gemma 3 12B | 긴 실제 로그에는 4비트 대신 K8V4를 쓴다(사후). 비슷한 줄이 많은 문서는 16K 이하, 긴 실제 로그는 32K 이하로 나눠 넣는다 |
| Llama 3.2 3B | 4비트를 써도 된다(합성 과제 기준). 긴 문서에서는 정답률 자체가 낮으니 나눠 넣는다 |
| Gemma 3 4B | 긴 문서 검색에는 쓰지 않는다(129K 문장 정답률 4%) |
| Qwen2.5-7B | K를 4비트로 두지 않는다(사후) |

- 8비트 KV는 잰 모든 합성 과제에서 압축 없음과 차이가 없었다.
- 해시나 IP 같은 정확한 값은 grep 같은 검색 도구로 찾는다. 모델은 찾은 줄을 읽고 설명하는 데 쓴다.
- 대가는 속도다. V100에서 4비트 KV는 Llama 3.1 8B의 답 생성 속도를 42% 낮췄다(58.8 → 34.2 tok/s). Gemma 3 12B는 4% 낮췄다. 이 결과는 역양자화를 어텐션 커널에 합치지 않는 경로에서 나온 것이라 GPU마다 다를 수 있다.

## 확인 도우미 (`ask`)와 시연 페이지

답 하나에 대해 다음 세 단계로 의심스러운지 알려 준다.

1. **문자열 확인.** 숫자·해시·IP로 답했는데 그 값이 문서에 그대로 없으면 경고한다.
2. **확신도.** 토큰마다 (1위 확률 − 2위 확률)을 구해 평균한 값이 0.79 이하면 경고한다.
3. **길이 주의.** 등록 실험에서 잰 "믿을 수 있는 길이"를 넘으면 표시만 한다.

```bash
python -m memcliff ask --doc doc.txt --question "What is the access code for the old archive room?" \
  --kind number --model-id llama31-8b-q4km --kv q4_0-q4_0
```

사후 데이터로 판정한 결과, 미리 정한 기준("거절이 아닌 오답의 50% 이상을 경고 20% 이하로 잡는다")은 **통과하지 못했다.** 잡은 오답은 39%였다. 문장 검색의 오답은 잘 잡았지만, 비슷한 줄 사이의 오답은 확신도로 거의 잡지 못했다. 질문한 키와 답한 값을 기계로 대조하는 확인이 다음 과제다.

`demo/index.html`은 인터넷 없이 브라우저에서 열린다. 데이터는 `python -m memcliff export-demo`로 만든 `demo/data.js`를 읽는다.

## 재현하기

준비물은 NVIDIA GPU, nvcc(CUDA 12.x), conda다. 관리자 권한은 필요 없다. 전체 순서와 문제 해결은 [`docs/runbook.md`](docs/runbook.md)(0~19단계)에 있다.

```bash
git clone https://github.com/thecoldestm0ment/memory-cliff.git
cd memory-cliff
bash scripts/setup_server_env.sh            # 저장소 안 .venv에 conda 환경을 만든다
conda activate "$PWD/.venv"
python -m pytest -q

bash scripts/fetch_data.sh essays           # 배경 문서. logs는 S6, sysmon은 S8 자료
# 모델: Hugging Face의 GGUF 파일을 ~/models에 받는다 (runbook 2단계)
CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh    # V100은 70. 생략하면 nvidia-smi 값을 쓴다

python -m memcliff check --gpus 0,1
python -m memcliff gen-tasks --model-id llama31-8b-q4km --gpus 0,1
python -m memcliff dry-run --gpus 0,1
python -m memcliff run --phases 1 --gpus 0,1 --port 8090
python -m memcliff analyze --run-id run1
python scripts/make_figures.py --work <분석 폴더> --out figures
```

- 같은 조건을 다시 돌리면 출력이 글자 하나까지 같다.
- Llama 3.1과 3.2의 대화 틀은 프롬프트에 생성 날짜를 넣는다. 그래서 다른 날 과제를 만들면 sha256이 달라진다. 과제 파일 자체를 보관해야 한다.

## 저장소 구조

```text
memcliff/                 측정 하네스 (python -m memcliff)
  tasks.py haystack.py needles.py special_docs.py sysmon.py tokenizer.py
                          과제 만들기 (배경 문서 + 바늘)
  server.py runner.py memory.py
                          llama-server 실행, 시행 기록과 이어서 돌리기, 메모리 곡선
  scoring.py analysis.py posthoc.py
                          채점, 사전 등록 분석, 사후 비교
  verify.py ask.py demo_export.py
                          확인 도우미, 시연 데이터 내보내기
  cli.py config.py        명령, 실험 설정(단계, 모델 조합, 과제)
scripts/                  서버 환경, llama.cpp 빌드, 데이터 받기, 그림, 재분석
docs/                     설계, 사전 등록, 사후 계획, 실행 순서서, README 그림(figures/)
demo/                     시연 페이지 (오프라인)
tests/                    테스트
```

| 문서 | 내용 |
| --- | --- |
| [`docs/design.md`](docs/design.md) | 설계 (변수, 지표, 예상 지적과 대응) |
| [`docs/preregistration.md`](docs/preregistration.md) | 사전 분석 계획 |
| [`docs/posthoc_plan.md`](docs/posthoc_plan.md) | 사후 탐색 1~6차 계획 |
| [`docs/reanalysis_plan.md`](docs/reanalysis_plan.md) | GPU 없이 하는 재분석 계획 |
| [`docs/verifier_plan.md`](docs/verifier_plan.md) | 확인 도우미 기준과 판정 |
| [`docs/runbook.md`](docs/runbook.md) | 실행 순서서 |
| [`docs/plan.md`](docs/plan.md) | 구현 계획 |

## 한계

- 바늘 하나 찾기는 쉽게 천장에 닿는 과제다. "효과 없음"은 4비트 단일 바늘 검색에 한정된다.
- KV는 q8_0과 q4_0만 쟀다. 2~3비트는 다루지 않았다.
- 하다마드 회전이 켜진 빌드의 결과다. 회전이 없는 옛 빌드나 다른 엔진에서는 손해가 더 클 수 있다. Gemma 3 12B에서 회전을 끄면 4비트 손해가 −6.5%p였다(사후).
- 속도와 메모리는 V100(Volta)에서 쟀다. 12 GB 값은 메모리 곡선에서 계산한 것이다.
- 실제 로그 과제(S8, Gemma S6)는 사후 탐색이다. 답이 없는 조각에서 모델이 값을 지어내는 비율은 재지 않았다.

## 개발 방식

구현 계획과 코드는 AI 코딩 도구(Claude Code)와 함께 작성했습니다. 연구실 서버에서는 AI 에이전트 없이 `docs/runbook.md`의 스크립트를 직접 실행했습니다.

## 데이터

자료 폴더(`data/`, `tasks/`, `results/`)는 커밋하지 않는다. `scripts/fetch_data.sh`가 고정한 주소에서 자료를 받고 내용을 대조한다.

- 배경 문서: Paul Graham 에세이(`gkamradt/needle-in-a-haystack`, 고정 커밋, 파일 수와 sha256 대조)
- S6: Loghub의 OpenSSH 로그(Zenodo). 쓰기 전에 사용 조건을 확인한다
- S8: EVTX-ATTACK-SAMPLES(GPL-3.0). 자료와 S8 과제 파일은 저장소에 넣지 않고, 크기와 sha256만 대조한다
