---
tags:
  - memorycliff/runbook
작성 날짜: 2026-11-13
---
# 기억 절벽 — 연구실 서버 실행 순서서

연구실 서버에서 **사람이 직접** 따라 하는 순서다. 서버에는 AI 에이전트를 설치하지 않는다 (지도교수 지시). 서버에서 도는 것은 이 저장소의 Python·셸 스크립트와 llama.cpp뿐이다.

- **서버**: NVIDIA RTX 3090 (Ampere, compute capability 8.6, 24 GB), 사용자당 RAM 64 GB, **sudo 없음**. 시스템 전체에 설치해야 하는 것은 선배에게 부탁한다. 이 문서의 스크립트는 sudo·apt를 쓰지 않는다.
- 명령은 모두 **저장소 폴더**(`~/memory-cliff`)에서 실행한다. 아래 `$`는 셸 프롬프트다.
- 서버에서는 **코드를 고치지 않는다.** 고칠 것이 생기면 결과를 집으로 보내고, 집에서 고친 코드를 `git pull`로 받는다.
- 몇 시간 걸리는 명령(5·9·10·11단계)은 접속이 끊겨도 계속 돌도록 `tmux`(또는 `screen`) 안에서 실행한다. 둘 다 없으면 `nohup ... &`를 쓴다 (9단계 예시).
- 집으로 보내는 시점: **6단계(`dry-run --capture-fallback`)와 7단계(`copy-check`) 뒤에 반드시 멈추고** 결과를 집에서 확인한 뒤 9단계로 간다.

---

## 0단계: 사전 점검 (읽기만 하는 명령)
아무것도 설치하지 않고 확인만 한다. 결과를 적어 둔다.

```bash
$ nvidia-smi                       # 위쪽에 Driver Version, CUDA Version(드라이버가 지원하는 최대 CUDA), 아래에 RTX 3090 / 24576MiB
$ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$ nvcc --version || ls -d /usr/local/cuda*/bin/nvcc   # CUDA 툴킷(빌드용 컴파일러). "release 12.x" 등
$ gcc --version | head -1; g++ --version | head -1; make --version | head -1; git --version
$ python3 --version                # 3.10 이상이어야 한다
$ python3 -m venv --help > /dev/null && echo venv-ok
$ df -h ~                          # 여유 40 GB 이상 (모델 약 21 GB + llama.cpp 빌드 + 과제·결과)
$ curl -sI https://github.com | head -1; curl -sI https://huggingface.co | head -1   # HTTP/2 200 (또는 301/302)
$ nproc; free -g
$ command -v tmux screen
```

기대하는 것과 없을 때:
| 확인 | 기대 | 없으면 |
| --- | --- | --- |
| `nvidia-smi` | RTX 3090, 24576MiB, CUDA Version 12.x 이상 | 선배에게 문의 (드라이버) |
| `nvcc` | `release 12.x` (드라이버의 CUDA Version 이하) | 선배에게 CUDA 툴킷 설치 부탁, 또는 아래 Miniforge 방법 |
| gcc·g++·make·git | 버전이 나옴 | 선배에게 부탁 (build-essential, git) |
| `python3` | 3.10 이상, `venv-ok` | 선배에게 python3-venv(예: python3.10-venv) 부탁, 또는 Miniforge |
| 디스크 | 40 GB 이상 | 정리하거나 다른 위치를 쓰고 그 경로를 명령에 넘긴다 |
| github.com·huggingface.co | 응답이 옴 | 프록시 설정을 선배에게 확인 |

**선배에게 부탁할 목록** (없는 것만): 드라이버와 맞는 CUDA 툴킷(`nvcc`), `python3-venv`, `gcc`/`g++`/`make`/`git`.

**sudo 없이 해결하는 방법 (Miniforge)**: 홈 폴더에 conda를 설치하고 그 안에 Python과 CUDA 컴파일러를 받는다. `cuda-version`은 `nvidia-smi`의 CUDA Version과 **주 버전이 같고 그보다 높지 않은** 값으로 한다 (예: 드라이버가 12.4면 12.4).
```bash
$ curl -fsSLo ~/Miniforge3.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
$ bash ~/Miniforge3.sh -b -p ~/miniforge3
$ source ~/miniforge3/bin/activate
$ conda create -y -n memcliff -c conda-forge python=3.11 cuda-version=12.4 cuda-nvcc cuda-cudart-dev libcublas-dev
$ conda activate memcliff
$ nvcc --version                   # conda 환경의 nvcc
```
- 시스템 gcc가 이 nvcc에 비해 너무 새 버전이라 빌드가 실패하면 같은 환경에 `conda install -y -c conda-forge gxx=12`.
- 이 방법을 썼다면 1단계의 `python3` 대신 conda 환경의 `python`으로 가상환경을 만들고, **빌드할 때와 실험할 때 모두** 먼저 `source ~/miniforge3/bin/activate && conda activate memcliff`를 한다 (llama-server가 conda의 CUDA 라이브러리를 쓴다).

---

## 1단계: 저장소 받기
```bash
$ cd ~
$ git clone <memory-cliff 비공개 저장소 주소> memory-cliff   # 본인 GitHub 인증(토큰 등)으로
$ cd ~/memory-cliff
$ git checkout <실험용 브랜치>        # 집에서 알려 준 브랜치·커밋
$ git log -1 --oneline
$ git log --diff-filter=A --oneline -- docs/preregistration.md   # 사전 등록 커밋이 보여야 한다
$ python3 -m venv .venv               # Miniforge를 썼다면: python -m venv .venv
$ .venv/bin/pip install -e ".[dev]" huggingface_hub
$ .venv/bin/python -m pytest -q       # 기대: "... passed, 1 skipped" (실패 0)
```

## 2단계: 데이터·모델 받기
```bash
$ scripts/fetch_data.sh essays
```
기대: `essays: 49 files in .../data/essays (digest 448488d4..., commit 021385d6...)`. 내용이 고정값과 다르면 오류로 멈춘다.

```bash
$ scripts/fetch_data.sh logs
```
- 먼저 **NOTICE**가 나온다. Loghub(https://github.com/logpai/loghub)와 Zenodo 페이지에서 **데이터 사용 조건을 읽고 확인**한 뒤 진행한다 (설계 11절의 미확인 항목). 확인한 내용·날짜를 메모한다.
- 기대: `logs: .../data/logs/openssh.log (수십만 lines, sha256 ...)`. 이 sha256을 메모한다.
- 다른 로그를 쓰려면 `MEMCLIFF_LOGS_URL=<주소> scripts/fetch_data.sh logs`.

모델 (약 21 GB):
```bash
$ mkdir -p ~/models
$ .venv/bin/hf download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf --local-dir ~/models
$ .venv/bin/hf download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q8_0.gguf --local-dir ~/models
$ .venv/bin/hf download ggml-org/gemma-3-12b-it-GGUF gemma-3-12b-it-Q4_K_M.gguf --local-dir ~/models
$ ls -l ~/models
```
- `hf`가 없다는 오류면 같은 인자로 `.venv/bin/huggingface-cli download ...`.
- 파일 이름은 `memcliff/config.py`의 `COMBOS`와 **정확히 같아야** 한다 (`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`, `Meta-Llama-3.1-8B-Instruct-Q8_0.gguf`, `gemma-3-12b-it-Q4_K_M.gguf`). 크기는 대략 4.9 GB, 8.5 GB, 7.3 GB.
- 모델 사용 조건(Llama 3.1 Community License, Gemma Terms of Use)을 확인한다. 모델 파일의 sha256은 4단계 `check`가 기록한다.

## 3단계: llama.cpp 빌드
```bash
$ scripts/build_llamacpp.sh            # ~/llama.cpp 에 고정 태그로 받아 CUDA 빌드
```
- 공용 서버라 CPU를 덜 쓰려면 `scripts/build_llamacpp.sh --jobs 8`.
- 기본으로 **RTX 3090용(sm_86)만** 컴파일한다 (`CUDA_ARCHITECTURES` 기본값 86). 여섯 가지 FlashAttention K/V 조합을 모두 넣는 빌드라 아키텍처를 하나로 줄여야 빨리 끝난다. 다른 GPU면 예: `CUDA_ARCHITECTURES=89 scripts/build_llamacpp.sh`.
- `nvcc`가 없으면 바로 `error: nvcc (the CUDA compiler) was not found ...`로 멈춘다 → 0단계.

기대하는 끝부분:
```text
build options:
  CMAKE_BUILD_TYPE:STRING=Release
  CMAKE_CUDA_ARCHITECTURES:STRING=86
  GGML_CUDA:BOOL=ON
  GGML_CUDA_FA_QUANTS:STRING=f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0
version: ...
/home/<나>/llama.cpp/build/bin/llama-server
```
이후 명령에서 쓰도록 변수로 둔다 (새 터미널마다 다시):
```bash
$ cd ~/memory-cliff
$ BIN=~/llama.cpp/build/bin/llama-server
$ MODELS=~/models
$ nvidia-smi -L                       # GPU 목록. 두 줄 이상이면 바로 아래 줄도
$ export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0   # GPU가 여러 개일 때만: 0번 하나만 쓴다
```
- 실험은 GPU 하나로 한다. GPU가 여러 개 보이는데 `CUDA_VISIBLE_DEVICES`가 없으면 4단계 `check`가 실패한다. 메모리 측정은 0번 GPU를 읽으므로 0번을 쓴다.
- `LLAMA_`·`GGML_`·`CUDA_`로 시작하는 환경 변수는 결과 폴더마다 기록되고, 이어서 실행할 때 다르면 실행이 거부된다. 새 터미널에서도 **같은 변수**를 설정한다 (위의 `export`를 빠뜨리지 않는다). llama-server에는 `LLAMA_ARG_`로 시작하는 변수가 전달되지 않는다.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY`가 설정돼 있으면(`echo $GGML_CUDA_ENABLE_UNIFIED_MEMORY`) 실험 명령이 실행을 거부한다. `unset GGML_CUDA_ENABLE_UNIFIED_MEMORY`로 지운다.

## 4단계: 환경 점검 `check`
```bash
$ .venv/bin/python -m memcliff check --binary $BIN --models $MODELS
```
- 모델 3개의 sha256을 계산하느라 1분쯤 걸린다.
- 기대: `wrote results/run1/env-<UTC 시각>.json (and results/run1/env.json)`, `check OK`.
- `check`를 실행할 때마다 `env-<UTC 시각>.json`이 새로 남는다 (덮어쓰지 않음). `env.json`은 가장 최근 것의 사본이다.
- 기록되는 것: GPU 이름·메모리·드라이버, `llama-server --version`, llama.cpp 태그와 빌드 옵션(`GGML_CUDA_FA`, `GGML_CUDA_FA_QUANTS` 포함), 모델 파일 sha256, Python·패키지 버전, 이 저장소 커밋, 디스크 여유, `LLAMA_*`·`GGML_*`·`CUDA_*` 환경 변수.
- `check FAILED`면 그 위의 `error:` 줄을 읽는다 (문제 해결 절 참고). 다른 GPU 프로세스가 있거나, GPU가 여러 개인데 `CUDA_VISIBLE_DEVICES`가 없거나, CUDA 빌드인데 `nvidia-smi`가 없거나, 빌드에 FlashAttention 커널이 없으면(`GGML_CUDA_FA=OFF`) 실패한다.

## 5단계: 과제 만들기 `gen-tasks` (모델 3개)
```bash
$ .venv/bin/python -m memcliff gen-tasks --model-id llama31-8b-q4km --binary $BIN --models $MODELS
$ .venv/bin/python -m memcliff gen-tasks --model-id llama31-8b-q8   --binary $BIN --models $MODELS
$ .venv/bin/python -m memcliff gen-tasks --model-id gemma3-12b-q4km --binary $BIN --models $MODELS
$ cat tasks/*/manifest.json
```
- 그 모델의 토크나이저로 문서 길이를 맞추려고 서버를 잠깐 켠다 (답은 만들지 않음).
- `llama31-8b-q4km`은 S1·S2·S3·S3c·S4·S6 (S6에 `data/logs/openssh.log` 필요), 나머지 둘은 S1·S2·S3를 만든다. 시나리오마다 `tasks/<모델>/<S?>.jsonl: 200 tasks` 줄이 나온다.
- 끊기면 같은 명령을 다시 실행한다. 다 만든 시나리오 파일은 그대로 두고 나머지만 만든다.
- **`--lengths`·`--reps`는 쓰지 않는다** (집 확인용). 본 실험 명령은 전체 격자(길이 8 × 위치 5 × 반복 5)가 없으면 실행을 거부한다.
- **9단계(본 실행)를 시작한 뒤에는 `gen-tasks --force`를 하지 않는다.** 과제가 바뀌면 이미 시작한 결과 폴더는 이어서 실행되지 않는다 (`job_meta.json`이 과제 sha256을 비교해 거부).

## 6단계: 짧은 시험 실행 `dry-run` (C1 → C3 → C2)
세 모델을 본 실행 전에 한 번씩 돌려 본다. 대체 경고 잡기(`--capture-fallback`)는 **처음 C1에서 한 번만** 붙인다.
```bash
$ .venv/bin/python -m memcliff dry-run --binary $BIN --models $MODELS --capture-fallback
$ .venv/bin/python -m memcliff dry-run --combo C3 --binary $BIN --models $MODELS
$ .venv/bin/python -m memcliff dry-run --combo C2 --binary $BIN --models $MODELS
```
- C1(첫 줄): KV 6조건 × S1~S3 × 길이 2K·8K × 위치 0.5 × 반복 0 = 36회, 그리고 대체 경고를 일부러 내는 `q5_1-q5_1` 한 조건(6회). 결과: `results/run1/dry_run/`.
- C3(Gemma 3 12B)·C2(Llama 8B Q8_0): 각각 기본 3조건 × 6회 = 18회. Gemma는 로그 모양(KV 캐시 두 개, iSWA)과 FlashAttention 커널(head-dim 256)이 Llama와 달라서 본 실행 전에 확인한다. 결과: `results/run1/dry_run_C3/`, `results/run1/dry_run_C2/` (모델마다 폴더가 따로라 `job_meta.json`도 모델마다).
- 기대하는 요약표: 모든 조건 `status ok`, `valid 6/6`, `invalid 0`, `K/V in log`가 조건과 같음(예: `q4_0/f16`), `fallback no`. C3은 KV 캐시가 두 개라도 `f16/f16`처럼 한 쌍으로 나온다.
- 첫 C1 실행의 `--capture-fallback (C1 q5_1-q5_1)` 부분에 **대체 경고 줄**이 나온다 (예: `... no FlashAttention vector kernel compiled for K/V types q5_1-q5_1, converting K and V to f16 instead (slow) ...`). 이 줄이 본 실험의 대체 경고 감지를 좁히는 데 쓰인다.
- 섞은 조건(`q4_0-f16`, `f16-q4_0`, `q8_0-q4_0`)이 `kv_mismatch`면 빌드에 그 조합이 빠진 것이다 → 3단계를 `--clean`으로 다시 한 뒤, 이전 시험 결과를 옮기고(`mv results/run1/dry_run results/run1/dry_run.old`; C3·C2면 `dry_run_C3`·`dry_run_C2`도 같은 식으로) 6단계를 다시 한다. 옮기지 않으면 "was started with a different build_options" 메시지로 실행을 거부한다.
- `status error`이고 `detail`이 `n_ctx mismatch`면 서버가 요청한 길이(131,072)보다 짧은 슬롯으로 켜진 것이다 (문제 해결 절).

## 7단계: 베끼기 능력 확인 `copy-check`
```bash
$ .venv/bin/python -m memcliff copy-check --binary $BIN --models $MODELS
```
- C1, f16-f16, 길이 2K, S1·S2·S3·S3c × 위치 5 × 반복 5 = 100회.
- 기대: 종류마다 `25/25`(또는 `24/25`) `pass`, 마지막에 `copy check PASSED`.
- **S3가 FAIL이면 멈춘다.** 해시 길이를 다시 정해야 한다 (설계 6-5). 그대로 8단계로 결과를 보낸다.

## 8단계: 결과를 집으로 보내 확인 (여기서 멈춤)
```bash
$ .venv/bin/python -m memcliff bundle --with-tasks
```
- `memcliff_run1.tar.gz`와 sha256이 나온다. `--with-tasks`는 과제 파일까지 넣는다 (집에서 채점할 때 필요; **처음 한 번만**, 과제는 바뀌지 않는다).
- 집 컴퓨터로 복사한다 (예: 집에서 `scp <id>@<서버>:~/memory-cliff/memcliff_run1.tar.gz .`, 또는 학교 클라우드). 집에서 `sha256sum memcliff_run1.tar.gz`가 서버에서 나온 값과 같은지 확인한다.
- 집에서 할 일: dry-run·copy-check 결과 확인, 대체 경고 줄로 `FALLBACK_RE`를 좁혀 커밋(사전 등록 변경 기록에 적음), 필요하면 해시 길이 재결정.
- 집에서 "진행"이 나오면 서버에서:
```bash
$ git pull
$ .venv/bin/python -m pytest -q
$ .venv/bin/python -m memcliff check --binary $BIN --models $MODELS   # 바뀐 커밋으로 env-<시각>.json을 새로 남김
```
  `git pull`로 과제 생성 코드가 바뀐 경우에만 5단계를 `--force`로 다시 한다 (집에서 알려 줌). 이 단계 뒤의 첫 `run --phase 1`이 만드는 `results/run1/phase1/job_meta.json`의 커밋이 **사전 등록된 코드 버전**이다.
- **9단계를 시작한 뒤에는 단계 사이에도 `git pull`을 하지 않는다** (집에서 따로 지시할 때만). 커밋이 바뀌면 이미 시작한 결과 폴더는 이어서 실행되지 않는다.

## 9단계: 본 실행 `run --phase 1` … `6`
사전 등록(`docs/preregistration.md`)이 커밋돼 있고 바뀌지 않았을 때만 실행된다. 단계는 설계 6-1-1 순서이고, GPU 시간이 모자라면 뒤에서부터 뺀다.

| 단계 | 내용 | 시도 수 | 어림 시간 (4090급 기준, 3090은 조금 더) |
| --- | --- | --- | --- |
| 1 | C1 f16-f16 → q8_0-q8_0 → q4_0-q4_0 × S1·S2·S3·S3c | 2,400 | 약 10~12시간 |
| 2 | C1 q4_0-f16 → f16-q4_0 → q8_0-q4_0 × S1~S3 | 1,800 | 약 8~9시간 |
| 3 | C1 기본 3조건 × S6 (로그) | 600 | 약 4~6시간 |
| 4 | C3 Gemma 기본 3조건 × S1~S3 | 1,800 | 약 11~13시간 |
| 5 | C2 Llama 8비트 기본 3조건 × S1~S3 | 1,800 | 약 8~9시간 |
| 6 | C1 기본 3조건 × S4 (닮은꼴) | 600 | 약 4~6시간 |

tmux 안에서:
```bash
$ tmux new -s memcliff
$ .venv/bin/python -m memcliff run --phase 1 --binary $BIN --models $MODELS 2>&1 | tee -a results/run1/console_phase1.log
```
(나갈 때 `Ctrl-b d`, 다시 볼 때 `tmux attach -t memcliff`.) tmux가 없으면:
```bash
$ nohup .venv/bin/python -m memcliff run --phase 1 --binary $BIN --models $MODELS >> results/run1/console_phase1.log 2>&1 &
$ tail -f results/run1/console_phase1.log      # 보기만; Ctrl-C는 tail만 멈춘다
```
**뒤에서 도는 실행을 멈추려면** (nohup으로 띄워 Ctrl-C를 누를 화면이 없을 때):
```bash
$ pgrep -u $USER -fa "memcliff"                 # 왼쪽 숫자가 pid. "python -m memcliff run ..." 줄을 찾는다
$ kill -INT <pid>                               # Ctrl-C와 같다: llama-server와 GPU 기록을 끄고 멈춘다
$ tail -3 results/run1/console_phase1.log       # "interrupted; run the same command again to resume"
```
- `kill <pid>`(TERM)도 같게 멈춘다. `kill -9`는 쓰지 않는다 (llama-server가 남는다; 남았으면 `pkill -u $USER -f llama-server`).
- 다시 시작할 때는 같은 명령을 다시 실행한다 (기록된 시도는 건너뜀).
- tmux·nohup 없이 그냥 띄운 실행은 터미널이 닫히면 같은 방식으로 멈춘다 (몇 시간 걸리는 명령은 tmux나 nohup으로).

화면에 나오는 것:
- 조건마다 `[C1 f16-f16] 800 of 800 trials to run` → `starting llama-server f16-f16 ctx 131072` → 10회마다 `trial 10/800, 3.2 min` → `[C1 f16-f16] ok (ctx 131072, ...)`.
- 끝에 요약표 (`status`, `ctx`, `valid`, `invalid`, `K/V in log`, `fallback`, `oom_lengths`, 서버 로그 경로).
- 조건마다 `results/run1/phase1/status.jsonl`에 한 줄: `{"phase": 1, "combo": "C1", "kv": "f16-f16", "status": "ok", "ctx_used": 131072, "oom_lengths": [], "shared_gpu": false, "log": "...", "ts": "..."}`. 시도마다의 기록(`answers_*.jsonl`)에는 그 시도를 처리한 서버 크기 `ctx`가 들어간다.
- 결과 폴더를 처음 시작할 때 `job_meta.json`(과제 sha256, 저장소 커밋, llama-server 버전, 빌드 옵션, 모델 파일)이 생긴다.

**메모리 부족은 실패가 아니다.** 서버가 최대 길이 131,072로 켜지지 않으면 100,352 → 67,584 → … 로 한 단계씩 줄여 다시 켜고, 들어가는 길이까지만 잰다. 못 잰 길이는 `oom_lengths`에 남고 분석에서 "메모리 부족" 칸이 된다.
- 24 GB 카드에서 **C2(Llama 8B Q8_0 가중치) f16-f16은 128K 단계가 들어가지 않을 것으로 예상**한다. 96K 단계(ctx 100,352)로 내려가고 `oom_lengths: [129024]`가 기록되면 **예상대로이고 정상**이다.
- **C1 f16-f16의 128K는 아슬아슬하다** (가중치 약 4.9 GB + KV 캐시 16 GiB + 계산 버퍼). 들어가지 않아도 같은 방식으로 기록된다.
- 실행 중 서버가 메모리 부족으로 죽으면 한 단계 작은 크기로 다시 켜서 남은 시도를 잇는다.
- 같은 명령을 다시 실행해도 **이미 메모리 부족으로 기록된 길이는 다시 시도하지 않는다** (`... complete ...; lengths [129024] not measured ...`). GPU가 그때 다른 프로세스와 함께 쓰였던 경우처럼 다시 재 볼 이유가 있을 때만 집과 상의한 뒤 `--retry-oom`을 붙인다.

**`kv_mismatch`가 나오면 여기서 멈춘다.** 화면 끝에 `STOP: kv_mismatch in ...`이 나온다. 같은 명령을 다시 실행하지 말고 결과를 묶어(`bundle`) 집으로 보낸다. 그 조건은 **그 결과 폴더**(예: `run1/phase2`)에서 제외되고 (같은 조건의 다른 단계 결과는 그대로 쓰인다), 빌드를 고친 뒤 집에서 알려 주는 **새 `--run-id`**(예: `--run-id run2`)로 그 단계를 다시 잰다 (같은 `run1/phase2`에서는 다시 실행되지 않는다). 집에서 계속하라고 한 뒤 다른 단계에서 같은 조건을 돌리면 `warning: ... another job folder of this --run-id has a kv_mismatch line ...`이 나오지만 그대로 진행된다.

매일 아침(또는 단계가 끝날 때마다) 결과를 묶어 집으로 보낸다:
```bash
$ .venv/bin/python -m memcliff bundle          # 과제 파일은 8단계에서 이미 보냈으므로 --with-tasks 없이
```

단계 2~6도 같은 방식: `run --phase 2`, `run --phase 3`, …

## 10단계: 메모리 곡선 `memory-curve`
설계 6-1-1의 7번: 각 조합을 처음 돌리는 무렵에 함께 한다 (C1은 단계 1 뒤, C3은 단계 4 뒤, C2는 단계 5 뒤). 조합당 약 20~30분. GPU를 혼자 쓸 때만 실행된다.
```bash
$ .venv/bin/python -m memcliff memory-curve --combo C1 --binary $BIN --models $MODELS
$ .venv/bin/python -m memcliff memory-curve --combo C3 --binary $BIN --models $MODELS
$ .venv/bin/python -m memcliff memory-curve --combo C2 --binary $BIN --models $MODELS
```
- C1은 KV 6조건, C2·C3은 3조건 × 서버 최대 길이 4,096 · 16,384 · 32,768 · 65,536 · 98,304 · 131,072.
- 기대: 표 (`kv`, `ctx`, `status`, `idle MiB`, `loaded MiB`, `KV MiB`, `GPU compute MiB`, `host compute MiB`). 큰 ctx에서 `oom`은 정상이다. 결과: `results/run1/memory/<조합>.jsonl`과 `memory/job_meta_<조합>.json`(버전, 곡선 전후의 다른 GPU 프로세스).
- 곡선은 이어서 재지 않는다. **중간에 끊긴 곡선**(Ctrl-C, 접속 끊김, 오류)이나 다시 재야 하는 곡선은 그 조합의 곡선 파일, **짝인 `job_meta_<조합>.json`**, 서버 로그 폴더를 함께 옮긴 뒤 같은 명령을 다시 실행한다 (옮기지 않으면 `... exists ...`로 실행을 거부하고, 옮길 명령을 알려 준다). 분석은 `memory/<조합>.jsonl`만 읽으므로 옮긴 파일은 쓰이지 않는다. C1의 예:
```bash
$ D=results/run1/memory/aborted-$(date -u +%Y%m%dT%H%M%SZ)
$ mkdir -p $D && mv results/run1/memory/C1.jsonl results/run1/memory/job_meta_C1.json results/run1/memory/logs/C1 $D/
$ .venv/bin/python -m memcliff memory-curve --combo C1 --binary $BIN --models $MODELS
```
  (C3·C2면 세 이름의 `C1`을 바꾼다. `logs/C1`이 없다는 메시지는 무시해도 된다.)
- 다른 GPU 프로세스가 있으면 실행을 거부한다. 집과 상의해 어쩔 수 없이 `--allow-shared`로 재면 점마다 `shared_gpu`가 기록되고, 그 점에서 나온 값은 분석에서 따로 표시된다.

## 11단계: 재현성 확인 `rerun-subset` (마지막)
```bash
$ .venv/bin/python -m memcliff rerun-subset --binary $BIN --models $MODELS 2>&1 | tee -a results/run1/console_rerun.log
```
C1 f16-f16·q4_0-q4_0 × S1~S3 × 반복 0 × 모든 위치·길이 = 240회 → `results/run1/rerun/`. 약 1시간.

## 12단계: 마지막 묶기와 복사
```bash
$ .venv/bin/python -m memcliff bundle
```
`memcliff_run1.tar.gz`를 집으로 복사하고 sha256을 비교한다. 서버의 `results/`, `tasks/`, 모델은 분석이 끝날 때까지 지우지 않는다.

---

## 중단된 뒤 이어서 하기
- **같은 명령을 다시 실행하면 된다.** 이미 기록된 시도는 건너뛰고, 요청 실패로 기록된 시도는 다시 돌린다. 결과 파일 마지막 줄이 쓰다 만 상태여도 그 시도만 다시 한다.
- 더 할 것이 없는 조건은 `[C1 f16-f16] complete: ...`로 넘어간다. 메모리 부족으로 기록된 길이는 다시 시도하지 않는다 (`--retry-oom`일 때만).
- 이어서 실행하다 서버가 잠깐 안 켜져 `error` 줄이 붙어도 이미 모은 결과는 그대로 쓰인다. 같은 명령을 다시 실행하면 된다.
- `kv_mismatch`가 기록된 조건은 같은 결과 폴더에서 다시 실행되지 않는다 (위 9단계의 멈춤 규칙).
- `Ctrl-C`로 멈추면 서버도 함께 꺼진다 (`interrupted; run the same command again to resume`). 뒤에서 도는 실행은 `kill -INT <pid>`로 같게 멈춘다 (9단계).
- 터미널이 강제로 끊겨 llama-server가 남았는지 확인: `pgrep -u $USER -fa llama-server`. 남았으면 `pkill -u $USER -f llama-server`.
- `status.jsonl`에는 실행할 때마다 줄이 붙는다 (지우거나 고치지 않는다).
- `... was started with a different ... use a new --run-id`: 그 결과 폴더를 시작한 뒤 저장소 커밋·과제·llama-server·빌드·모델 중 무엇이 바뀌었다. 이어서 실행하면 버전이 섞이므로 거부된 것이다. 서버에서 무엇을 바꿨는지(`git status`, `git log -1`) 확인하고 집에 물어본다. 되돌릴 수 없으면 집에서 알려 주는 새 `--run-id`로 실행한다.

## 문제 해결
**메모리 부족 (`status: "oom"` 또는 `oom_lengths`)**
- 위 9단계 설명대로 예상된 경우(C2 f16-f16의 128K 등)면 그대로 둔다.
- 모든 크기에서 `oom`이면 다른 프로세스가 GPU를 쓰는지 `nvidia-smi`로 본다. 남은 llama-server가 있으면 `pkill -u $USER -f llama-server` 뒤 같은 명령을 다시 실행한다 (`oom` 줄만 있는 조건은 처음부터 다시 시도된다).
- 다른 프로세스 때문에 일부 길이만 메모리 부족으로 기록됐다면, 그 프로세스가 끝난 뒤 집과 상의해 `--retry-oom`으로 그 길이만 다시 시도할 수 있다.

**`kv_mismatch`**
- **본 실행(`run`, `rerun-subset`) 중이면 멈추는 지점이다.** 같은 명령을 다시 실행하지 않는다. `bundle`로 결과를 묶어 집으로 보낸다.
- `status.jsonl`의 `detail`과 `log`(서버 로그 경로)를 본다.
  - `requested K/V q4_0-f16, log shows K=f16 ...` 또는 `fallback warning ...`: 빌드에 그 K/V 조합이 빠졌거나 다른 빌드를 쓰고 있다. `check`를 다시 실행해 `GGML_CUDA_FA_QUANTS` 문제가 나오면 집과 상의한 뒤 `scripts/build_llamacpp.sh --clean`으로 다시 빌드한다.
  - 대체 경고가 아닌 줄이 잘못 걸린 것 같으면 서버에서 고치지 말고 로그를 집으로 보낸다.
- 그 조건은 그 결과 폴더(단계)에서 제외된다 (다른 조건과 같은 조건의 다른 단계는 계속 쓰인다). 다시 재는 것은 빌드를 고친 뒤 **집에서 알려 주는 새 `--run-id`**로 **그 단계 전체**를 한다 (분석은 다시 잰 단계에 원래 단계의 시나리오가 다 있어야 받아들인다). 같은 과제를 쓰므로 5단계는 다시 하지 않는다.
- `dry-run`(6단계)에서 나온 경우는 6단계의 설명대로 다시 빌드하고 `dry_run` 폴더를 옮긴 뒤 다시 한다.

**GPU를 다른 사람이 쓰고 있음**
- `check`가 `other processes are using the GPU: python (pid ..., ... MiB)`로 실패한다. `nvidia-smi`로 확인하고 주인에게 문의하거나 끝날 때까지 기다린다.
- 어쩔 수 없을 때만 `check --allow-shared`. `run`은 멈추지 않고 조건마다 `shared_gpu: true`로 기록한다. 정확도는 그대로 쓰지만 속도·메모리, 그리고 메모리 부족 결과(`ctx_used`, `oom_lengths`)는 다른 프로세스 때문에 달라졌을 수 있어 따로 표시된다. `memory-curve`는 혼자 쓸 때만 실행된다.

**빌드 실패**
- `nvcc ... not found`: 0단계 (선배에게 CUDA 툴킷 부탁, 또는 Miniforge 환경을 켠 뒤 다시).
- `unsupported GNU version` (gcc가 nvcc보다 새 버전): Miniforge 환경에 `gxx=12`를 넣고 다시 빌드, 또는 `scripts/build_llamacpp.sh -- -DCMAKE_CUDA_HOST_COMPILER=<맞는 g++ 경로>`.
- `Could not find CUDAToolkit` (conda의 nvcc를 쓸 때): `scripts/build_llamacpp.sh -- -DCUDAToolkit_ROOT=$CONDA_PREFIX`.
- `No space left on device`: `df -h ~` 확인, 정리 후 다시.
- 그 밖: 빌드 출력의 첫 `error` 줄을 집으로 보낸다. llama.cpp 태그는 바꾸지 않는다.

**환경·GPU 관련 메시지**
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY=... is set`: `unset GGML_CUDA_ENABLE_UNIFIED_MEMORY` 뒤 같은 명령을 다시 실행한다. 셸 설정 파일(`~/.bashrc` 등)에 들어 있으면 선배·집에 문의한다.
- `... GPUs are visible and CUDA_VISIBLE_DEVICES is not set`: 3단계의 `export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` 뒤 `check`를 다시 한다. 이후 모든 명령을 그 터미널(또는 같은 `export`를 한 터미널)에서 실행한다.
- `the llama.cpp build is a CUDA build (GGML_CUDA=ON) but nvidia-smi was not found`: `nvidia-smi`가 PATH에 있어야 한다 (선배에게 문의).
- `the CUDA build has GGML_CUDA_FA=OFF`: `scripts/build_llamacpp.sh --clean`으로 다시 빌드한다.
- `... was started with a different env_vars ...`: 그 결과 폴더를 시작할 때와 환경 변수가 다르다 (흔한 경우: 새 터미널에서 `export CUDA_VISIBLE_DEVICES=...`를 빠뜨림). 메시지의 두 값을 보고 같게 맞춘 뒤 다시 실행한다. 모르겠으면 집에 물어본다.
- `status: "error"`, `detail: "n_ctx mismatch ..."`: llama-server가 요청한 서버 최대 길이보다 짧은 슬롯으로 켜졌다. 서버 로그(`log`)에 `the slot context (...) exceeds the training context of the model (...) - capping`이 있으면 학습 길이가 짧은 다른 모델 파일을 쓰고 있다는 뜻이다. 모델 파일 이름(2단계)을 확인하고 로그를 집으로 보낸다.

**그 밖의 오류**
- `<명령> stopped: ...` 또는 `cannot read <파일> ...`: 메시지가 가리키는 파일(쓰다 끊긴 JSON, 지워졌거나 읽을 수 없는 파일 등)을 확인한다. 결과 파일은 손으로 고치지 않는다. 원인이 분명하지 않으면 메시지 전체와 그 파일을 집으로 보낸다.
- `port 8090 is already in use`: 남은 llama-server를 끄거나(`pkill -u $USER -f llama-server`) `--port 8091`.
- `status: "error"`: `detail`과 `log`의 서버 로그 끝부분을 본다. 같은 명령을 다시 실행하면 남은 시도를 잇는다. 되풀이되면 로그를 집으로 보낸다.
- `tasks/... not found` 또는 `... tasks this command needs are not in ...`: 5단계를 (그 모델에 대해) 다시 한다.
- `docs/preregistration.md is not committed ...`: 서버에서 이 파일을 고쳤거나 저장소가 덜 받아졌다. `git status`로 확인하고 `git checkout -- docs/preregistration.md`로 되돌린 뒤 `git pull`.
- `check`가 `llama.cpp source ... is at ..., expected b12342`: `scripts/build_llamacpp.sh`로 다시 빌드한다.
