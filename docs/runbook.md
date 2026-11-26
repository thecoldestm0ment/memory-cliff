---
tags:
  - memorycliff/runbook
작성 날짜: 2026-11-13
---
# 기억 절벽 — 연구실 서버 실행 순서서

연구실 서버에서 **사람이 직접** 따라 하는 순서다. 서버에는 AI 에이전트를 설치하지 않는다 (지도교수 지시). 서버에서 도는 것은 이 저장소의 Python·셸 스크립트와 llama.cpp뿐이다.

- **서버**: `v1005` (집의 ssh 설정 이름 `cpsgpu`). IBM POWER(`ppc64le`), AlmaLinux 8.10, Tesla V100-SXM2 16 GB × 4장, 드라이버 550.54.15, CUDA 12.4(`/usr/local/cuda-12.4`). **관리자 권한 없음**. git·python3 없음, 시스템 gcc는 8.5(너무 오래됨), conda 있음. 필요한 것은 모두 conda로 홈 폴더 안에 받는다.
- **접속**: 집 Windows PowerShell에서 `ssh cpsgpu`. VS Code Remote-SSH는 이 서버(POWER)에서 동작하지 않으므로 터미널 ssh만 쓴다.
- **GPU 쌍**: 모든 실험 조건은 GPU 2장 한 쌍으로 돈다. **쌍 A = GPU `0,1`, 포트 `8090`**, **쌍 B = GPU `2,3`, 포트 `8091`**. 9단계(핵심 단계)와 12단계(추가 단계)에서 두 쌍이 서로 다른 단계를 동시에 돌린다 (쌍마다 단계 목록을 `run --phases` 한 명령으로). 메모리 곡선(10단계)과 재현성 확인의 q4_0-q4_0(11단계)만 GPU 한 장으로 잰다 (쌍 B가 끝나면 GPU 2와 GPU 3에서, 포트 `8092`·`8093`).
- **시간**: 전체(8-1단계 배치 점검부터 12단계까지)의 계획은 72시간 안쪽이다. 핵심 단계(9단계), C1 메모리 곡선(10단계), 재현성 확인(11단계)은 80시간을 넘더라도 끝까지 돌린다. **80시간 상한은 추가 단계(12단계)만 자른다.** 순서: 핵심 단계(9단계) → 메모리 곡선(10단계)·재현성 확인(11단계) → 남은 시간만큼 추가 단계(12단계). 쌍 B가 쌍 A보다 먼저 끝나므로, 메모리 곡선과 한 장 재현성은 쌍 A가 단계 1을 도는 동안 쌍 B의 남는 시간에 GPU 2·3에서 돈다.
- 명령은 모두 **저장소 폴더**(`~/memory-cliff`)에서, **conda 환경을 켠 셸**에서 실행한다 (1단계 끝의 "셸 설정 줄"). 아래 `$`는 셸 프롬프트다.
- 서버에서는 **코드를 고치지 않는다.** 고칠 것이 생기면 결과를 집으로 보내고, 집에서 고친 코드를 `git pull`로 받는다.
- 오래 걸리는 명령(1·3·5·8·9·10·11·12·14단계)은 접속이 끊겨도 계속 돌도록 `tmux` 안에서 실행한다 (9단계에 쓰는 법). tmux가 없으면 `nohup ... &`를 쓴다 (9단계 예시).
- **8단계에서 반드시 멈춘다.** dry-run·copy-check·배치 점검 결과를 집으로 보내고, 집에서 다시 계산한 일정을 받은 뒤 9단계로 간다. 11단계 뒤에도 멈추고, 집에서 추가 단계의 목록을 받은 뒤 12단계로 간다. 그 밖에 아래에서 "멈춘다"고 한 곳에서도 멈추고 결과를 집으로 보낸다.

---

## 0단계: 사전 점검 (읽기만 하는 명령)
아무것도 설치하지 않고 확인만 한다. 결과를 메모해 두었다가 8단계에서 집으로 함께 보낸다.

```bash
$ uname -m                          # ppc64le
$ cat /etc/redhat-release           # AlmaLinux release 8.10 ...
$ conda --version
$ nvidia-smi                        # 위: Driver Version 550.54.15, CUDA Version 12.4 / 아래: Tesla V100-SXM2-16GB 4줄
$ nvidia-smi --query-gpu=index,uuid,name,memory.total,compute_cap --format=csv
$ nvidia-smi -i 0,1 --query-gpu=index,memory.used --format=csv,noheader -lms 200   # Ctrl-C로 멈춘다
$ nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
$ ls -l /usr/local/cuda-12.4/bin/nvcc && /usr/local/cuda-12.4/bin/nvcc --version   # release 12.4
$ df -h ~                           # 여유 50 GB 이상
$ curl -sI https://github.com | head -1; curl -sI https://huggingface.co | head -1
$ nproc
$ free -g                           # Mem: 줄의 total·available (GB)
$ command -v tmux screen
```

| 확인 | 기대 | 다르면 |
| --- | --- | --- |
| `uname -m` | `ppc64le` | 이 순서서는 POWER 서버용이다. 집에 알린다 |
| `conda --version` | 버전이 나옴 | 선배에게 conda를 불러오는 방법을 묻는다 (예: `source <conda 폴더>/etc/profile.d/conda.sh`) |
| `nvidia-smi` | V100-SXM2-16GB 4장, 드라이버 550.54.15 | 집에 알린다 |
| `--query-gpu=index,uuid,...` | 머리줄 뒤에 4줄. 줄마다 `GPU-`로 시작하는 uuid, 약 16 GB, `compute_cap` 7.0 | 그대로 적어서 집으로 |
| `-i 0,1 ... -lms 200` | GPU 0과 1의 줄이 각각 1초에 약 5번씩 나옴 | 훨씬 드물면 적어서 집으로 (긴 요청의 최대 메모리를 덜 읽게 된다) |
| `--query-compute-apps=...` | 오류 없이 머리줄(다른 프로세스가 있으면 그 줄도)이 나옴 | 오류 문구를 적어서 집으로 |
| `nvcc` | `release 12.4` | 선배에게 CUDA 툴킷 위치를 묻는다 |
| 디스크 | 50 GB 이상 (모델 약 21 GB, conda 환경, llama.cpp 빌드, 과제·결과) | 정리하거나 집에 문의 |
| github.com·huggingface.co | `HTTP/2 200` (또는 301/302) | 프록시 설정을 선배에게 확인 |
| `free -g` | `Mem:` 줄의 `total`과 `available`을 적는다 (Gemma(C3)는 긴 문서를 읽을 때 8,192토큰마다 그때까지의 상태를 호스트 RAM에 저장한다) | `available`이 몇 GB밖에 안 되면(다른 사용자가 RAM을 거의 다 씀) 적어서 집으로 |
| tmux | 경로가 나옴 | 9단계의 `nohup` 방법을 쓴다 |

---

## 1단계: 저장소 받기와 conda 환경
서버에는 git이 없다. 먼저 git만 담은 작은 conda 환경(`~/mc-tools`)을 만든다.
```bash
$ conda create -y -p ~/mc-tools -c conda-forge --override-channels git
$ ~/mc-tools/bin/git --version
```

**GitHub 토큰** (저장소가 비공개라 clone에 필요하다. 본인이 집 브라우저에서 직접 만든다):
1. GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token.
2. Repository access는 "Only select repositories"로 `memory-cliff` 하나만. Permissions → Repository permissions → Contents를 "Read-only"로. 만료일은 실험이 끝나는 날 뒤로.
3. 만든 토큰은 본인 비밀번호 관리자에만 보관한다. 이 문서, 서버의 파일, 메모에 적지 않는다.

```bash
$ cd ~
$ ~/mc-tools/bin/git clone https://github.com/thecoldestm0ment/memory-cliff.git
```
- `Username`에는 GitHub 사용자 이름, `Password`에는 위의 **토큰**을 넣는다 (붙여 넣어도 화면에 보이지 않는다). 토큰은 서버에 저장되지 않으므로 뒤의 `git pull` 때도 다시 묻는다.

```bash
$ cd ~/memory-cliff
$ ~/mc-tools/bin/git log -1 --oneline     # 집에서 알려 준 커밋과 같아야 한다
$ df -T ~/memory-cliff                     # Type 열 = 파일 시스템 종류
$ bash scripts/setup_server_env.sh         # 저장소 안 .venv에 conda 환경 (수십 분)
```
- 집에서 다른 브랜치를 알려 주면 `~/mc-tools/bin/git checkout <브랜치>` 뒤 다시 `git log -1 --oneline`.
- `df -T`의 종류가 `nfs`(또는 `nfs4`)면 적어서 집으로 보낸다. 결과 폴더의 잠금(`.lock`)이 flock을 쓰기 때문이다. 멈출 필요는 없다. 그 파일 시스템이 잠금을 못 하면 실험 명령이 `warning: could not lock ...` 한 줄을 내고 잠금 없이 돈다 (문제 해결 절).
- `setup_server_env.sh`는 conda-forge에서 Python 3.11, git, cmake, make, gcc 12(`gxx=12`), 분석용 패키지(numpy, pandas, scipy, matplotlib, requests, pytest)를 `~/memory-cliff/.venv`에 받는다. 끝에 버전 확인 줄들과 다음이 나온다:
```text
environment ready: /home/<나>/memory-cliff/.venv
next, type:
  conda activate "/home/<나>/memory-cliff/.venv"
```
- `error: conda not found on PATH. ...`: conda를 먼저 불러온다 (메시지의 `source ...` 줄, 또는 선배에게 문의).
- `error: ... already exists. Pass --update to install the packages ...`: 환경이 이미 있다. 이전 실행이 중간에 끊겼다면 `rm -rf ~/memory-cliff/.venv` 뒤 다시 한다.

### 셸 설정 줄 (지금, 그리고 새 ssh 접속·새 tmux 창마다)
```bash
$ cd ~/memory-cliff && conda activate "$PWD/.venv" && unset CUDA_VISIBLE_DEVICES && export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
```
- **이후 모든 단계는 이 줄을 친 셸에서 한다.** 빌드, `check`, 사전 분석 계획 확인이 이 환경의 `git`·`python`·gcc 12를 쓴다. 이 줄 없이 실행하면 git이 없어서 멈춘다.
- `unset CUDA_VISIBLE_DEVICES`: GPU는 명령의 `--gpus`(메모리 곡선은 `--gpu`)로 고른다. 셸에 `CUDA_VISIBLE_DEVICES`가 있으면 명령이 실행을 거부한다. 이 변수를 `~/.bashrc` 등에 넣지 않는다.
- `export no_proxy=... NO_PROXY=...`: 셸에 프록시(`http_proxy` 등)가 설정돼 있어도 이 서버 안(127.0.0.1)의 llama-server로 가는 연결은 프록시를 거치지 않게 한다. memcliff 자체도 그 연결에 프록시를 쓰지 않지만 한 번 더 막아 둔다. github·huggingface 연결은 그대로 프록시 설정을 따른다.
- `LLAMA_`·`GGML_`·`CUDA_`로 시작하는 환경 변수는 결과 폴더마다 기록되고, 이어서 실행할 때 다르면 실행이 거부된다. 모든 창에서 **같은 설정 줄**을 쓰는 이유다.
- `conda activate`가 `conda init`을 먼저 하라고 하면, 그 셸에서 `source "$(conda info --base)/etc/profile.d/conda.sh"`를 치고 설정 줄을 다시 친다.

확인:
```bash
$ which git python                     # 둘 다 /home/<나>/memory-cliff/.venv/bin/... 이어야 한다
$ git log --diff-filter=A --oneline -- docs/preregistration.md   # 사전 분석 계획 커밋이 보여야 한다
$ python -m pytest -q                  # 기대: "... passed, 1 skipped" (실패 0)
```
- 이후 명령은 모두 `python -m memcliff …`다 (켜 둔 환경의 python).
- `--binary`·`--models`는 쓰지 않는다. 기본값이 3단계가 만드는 `~/llama.cpp/build/bin/llama-server`와 2단계의 `~/models`다.

---

## 2단계: 데이터·모델 받기
```bash
$ bash scripts/fetch_data.sh essays
```
기대: `essays: 49 files in .../data/essays (digest 448488d4..., commit 021385d6...)`. 내용이 고정값과 다르면 오류로 멈춘다.

```bash
$ bash scripts/fetch_data.sh logs
```
- 먼저 **NOTICE**가 나온다. Loghub(https://github.com/logpai/loghub)와 Zenodo 페이지에서 **데이터 사용 조건을 읽고 확인**한 뒤 진행한다 (설계 11절의 미확인 항목). 확인한 내용·날짜를 메모한다.
- 기대: `logs: .../data/logs/openssh.log (수십만 lines, sha256 ...)`. 이 sha256을 메모한다.

모델 (약 21 GB). `hf` 명령은 이 환경에 없으므로 같은 저장소의 같은 파일을 `curl`로 받는다:
```bash
$ mkdir -p ~/models && cd ~/models
$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf
$ curl -fL --retry 3 -O https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/main/gemma-3-12b-it-Q4_K_M.gguf
$ ls -l ~/models
$ cd ~/memory-cliff
```
- 파일 이름은 `memcliff/config.py`의 `COMBOS`와 **정확히 같아야** 한다 (위 세 이름). 크기는 대략 4.9 GB, 8.5 GB, 7.3 GB.
- 받다가 끊겼으면 그 파일을 지우고 같은 줄을 다시 친다. 모델 파일의 sha256은 4단계 `check`가 기록한다.
- 모델 사용 조건(Llama 3.1 Community License, Gemma Terms of Use)을 확인한다.

---

## 3단계: llama.cpp 빌드
먼저 빌드 설정만 본다 (빌드하지 않음):
```bash
$ CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh --print-config
```
기대:
```text
CUDA_ARCHITECTURES=70
CMAKE=/home/<나>/memory-cliff/.venv/bin/cmake
CC=/home/<나>/memory-cliff/.venv/bin/powerpc64le-conda-linux-gnu-gcc
CXX=/home/<나>/memory-cliff/.venv/bin/powerpc64le-conda-linux-gnu-g++
CUDA_HOST_COMPILER=/home/<나>/memory-cliff/.venv/bin/powerpc64le-conda-linux-gnu-g++
NVCC=/usr/local/cuda-12.4/bin/nvcc
```
- `CUDA_ARCHITECTURES=70`(V100)이어야 한다.
- `CXX`와 `CUDA_HOST_COMPILER`가 `.venv` 안의 conda g++(gcc 12)여야 한다. `system default`면 시스템 gcc 8.5를 쓰게 되므로 **빌드하지 않는다**: 셸 설정 줄을 쳤는지, 1단계가 끝났는지 본다.
- `NVCC`가 `/usr/local/cuda/bin/nvcc`로 나와도 된다 (`/usr/local/cuda/bin/nvcc --version`이 `release 12.4`인지 본다). `not found`면 0단계의 nvcc 확인으로 돌아간다.

빌드 (tmux 안에서 하면 접속이 끊겨도 계속된다):
```bash
$ CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh
```
- `~/llama.cpp`에 고정 태그(b12342)로 받아 CUDA 빌드한다. 여섯 가지 FlashAttention K/V 조합을 모두 넣는 빌드라 오래 걸린다 (한 시간이 넘을 수 있다).
- 처음에 `nvcc: ... (release 12.4)`, `CUDA architectures: 70 (from CUDA_ARCHITECTURES)`, `C++ compiler: .../.venv/bin/powerpc64le-conda-linux-gnu-g++`가 나온다.
- 기대하는 끝부분 (줄 순서는 다를 수 있다):
```text
build options:
  CMAKE_BUILD_TYPE:STRING=Release
  CMAKE_CUDA_ARCHITECTURES:STRING=70
  CMAKE_CUDA_HOST_COMPILER:...=/home/<나>/memory-cliff/.venv/bin/powerpc64le-conda-linux-gnu-g++
  CMAKE_CXX_COMPILER:...=/home/<나>/memory-cliff/.venv/bin/powerpc64le-conda-linux-gnu-g++
  GGML_CUDA:BOOL=ON
  GGML_CUDA_FA_QUANTS:STRING=f16-f16;q8_0-q8_0;q4_0-q4_0;q4_0-f16;f16-q4_0;q8_0-q4_0
version: ...
/home/<나>/llama.cpp/build/bin/llama-server
```
- `error: git not found. Activate the conda env first ...`: 셸 설정 줄을 치고 다시 한다.
- 다른 오류는 문제 해결 절의 "빌드 실패".

---

## 4단계: 환경 점검 `check`
```bash
$ python -m memcliff check --gpus 0,1
```
- 모델 3개의 sha256을 계산하느라 몇 분 걸린다.
- 기대: `wrote results/run1/env-<UTC 시각>.json (and results/run1/env.json)`, 마지막 줄 `check OK`.
- `check`를 실행할 때마다 `env-<UTC 시각>.json`이 새로 남는다 (덮어쓰지 않음). `env.json`은 가장 최근 것의 사본이다.
- 기록되는 것: GPU 4장의 이름·메모리·드라이버와 고른 GPU(`gpus`, `gpu_names`), `llama-server --version`, llama.cpp 태그와 빌드 옵션, 모델 파일 sha256, Python·패키지 버전, 이 저장소 커밋, 디스크 여유, `LLAMA_*`·`GGML_*`·`CUDA_*` 환경 변수.
- `check FAILED`면 그 위의 `error:` 줄을 읽는다 (문제 해결 절). 흔한 원인: 셸 설정 줄을 치지 않음(`git is not on PATH: activate the conda env first (conda activate "$PWD/.venv")`), GPU 0·1에 다른 프로세스, 빌드에 FlashAttention 커널이 없음(`GGML_CUDA_FA=OFF`).
- GPU 명령에서 `--gpus`를 빠뜨리면 GPU가 4장 보이므로 `several GPUs are visible: pass --gpus, e.g. --gpus 0,1 ...`로 멈춘다. 이 순서서의 GPU 명령에는 늘 `--gpus`가 붙어 있다. 4~8단계의 점검은 쌍 A(`--gpus 0,1`) 하나로 충분하다 (8-1단계의 배치 점검만 두 쌍 모두).

---

## 5단계: 과제 만들기 `gen-tasks` (모델 3개)
```bash
$ python -m memcliff gen-tasks --model-id llama31-8b-q4km --gpus 0,1
$ python -m memcliff gen-tasks --model-id llama31-8b-q8 --gpus 0,1
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --gpus 0,1
$ cat tasks/*/manifest.json
```
- 과제는 이 서버의 새 저장소에서 처음부터 만든다 (집의 과제 파일을 가져오지 않는다).
- 그 모델의 토크나이저로 문서 길이를 맞추려고 서버를 잠깐 켠다 (답은 만들지 않음).
- 모델마다 그 모델의 단계가 쓰는 시나리오와, 메모리 곡선(10단계)이 쓰는 S1을 만든다: `llama31-8b-q4km`은 S1·S2·S3·S3c·S6 (S6에 `data/logs/openssh.log` 필요), `llama31-8b-q8`은 S1·S3, `gemma3-12b-q4km`은 S1·S2·S3. 시나리오마다 `tasks/<모델>/<S?>.jsonl: 200 tasks, ...` 줄이 나오고, 끝에 `tasks/<모델>/manifest.json: N files, generator 2`.
- `manifest.json`에는 파일별 sha256과 과제 생성기 버전 `"generator": 2`가 있다. 실험 명령은 더 낮은 버전으로 만든 과제를 `task files of <모델> were built by an older generator (version N); rebuild: gen-tasks --force ...`로 거부한다. 집에서 받은 커밋(`git pull`)이 이 버전을 올렸으면 집에서 알려 준다. 그때는 같은 명령에 `--force`를 붙여 다시 만든다.
- 끊기면 같은 명령을 다시 실행한다. 다 만든 시나리오 파일은 그대로 두고 나머지만 만든다.
- **집에서 만든 과제와 같은지 확인한다.** 아래는 집에서 같은 코드·같은 llama.cpp b12342·같은 GGUF로 만든 과제 파일의 sha256 앞 16자리다. 서버의 `gen-tasks` 출력 줄 `tasks/<모델>/<S?>.jsonl: 200 tasks, sha256 <앞 16자리>, ...`이 이 값과 같아야 한다 (이미 만들어 줄이 나오지 않은 파일은 `manifest.json`의 값의 앞 16자리). 하나라도 다르면 멈추고(6단계로 가지 않는다) `gen-tasks` 출력과 `tasks/*/manifest.json`을 집으로 보낸다.

  | 모델 | 시나리오 | sha256 앞 16자리 |
  | --- | --- | --- |
  | `llama31-8b-q4km` | S1 | `e065adc4ee423526` |
  | `llama31-8b-q4km` | S2 | `f3aeec038850eb88` |
  | `llama31-8b-q4km` | S3 | `a0895d8725423f92` |
  | `llama31-8b-q4km` | S3c | `a3ea3c35cd5e9e7b` |
  | `gemma3-12b-q4km` | S1 | `8cda60784b8578dd` |
  | `gemma3-12b-q4km` | S2 | `ec99b1a7d7fe9d61` |
  | `gemma3-12b-q4km` | S3 | `76496a0746fa755e` |

  S6과 `llama31-8b-q8`의 파일은 집에서 만들지 않았으므로 비교하지 않는다 (S6은 Loghub 사용 조건을 확인한 뒤, 추가 단계 5를 돌릴 때만 쓴다).
- **`--lengths`·`--reps`는 쓰지 않는다** (집 확인용). 본 실험 명령은 전체 격자(길이 8 × 위치 5 × 반복 5)가 없으면 실행을 거부한다.
- **9단계(본 실행)를 시작한 뒤에는 `gen-tasks --force`를 하지 않는다.** 과제가 바뀌면 이미 시작한 결과 폴더는 이어서 실행되지 않는다 (`job_meta.json`이 과제 sha256을 비교해 거부).

---

## 6단계: 짧은 시험 실행 `dry-run` (C1 → C3 → C2)
세 모델을 본 실행 전에 한 번씩 돌려 본다. 대체 경고 잡기(`--capture-fallback`)는 **처음 C1에서 한 번만** 붙인다.
```bash
$ python -m memcliff dry-run --gpus 0,1 --capture-fallback
```
- C1: KV 6조건 × S1~S3 × 길이 2K·8K × 위치 0.5 × 반복 0 = 36회, 그리고 대체 경고를 일부러 내는 `q5_1-q5_1` 한 조건(6회). 결과: `results/run1/dry_run/`.
- dry-run이 도는 동안 다른 창에서 `nvidia-smi`를 보면 GPU 0·1에만 메모리가 잡혀 있어야 한다.

**GPU 두 장을 썼는지 확인** (첫 dry-run 뒤 한 번):
```bash
$ grep -h -E "found [0-9]+ CUDA devices|Device [0-9]+:" results/run1/dry_run/server_logs/C1_f16-f16_ctx*.log
```
예:
```text
ggml_cuda_init: found 2 CUDA devices:
  Device 0: Tesla V100-SXM2-16GB, compute capability 7.0, VMM: yes
  Device 1: Tesla V100-SXM2-16GB, compute capability 7.0, VMM: yes
```
- `found 2 CUDA devices`와 V100 두 줄이어야 한다 (서버에는 GPU가 uuid로 두 장만 보이게 넘어간다). 1장이나 4장이면 **멈추고** 집으로 보낸다.
- 아무 줄도 나오지 않으면 (이 llama.cpp 버전의 문구가 다를 때) `head -60`으로 그 로그의 앞부분을 보고, CUDA 장치를 말하는 줄을 메모해 집으로 보낸다.
- 나온 줄을 메모해 dry-run 결과와 함께 집으로 보낸다 (서버 로그도 8단계 묶음에 들어간다).

이어서 C3와 C2:
```bash
$ python -m memcliff dry-run --combo C3 --gpus 0,1
$ python -m memcliff dry-run --combo C2 --gpus 0,1
```
- C3(Gemma 3 12B): f16-f16·q4_0-q4_0 × S1~S3 × 길이 2K·8K = 12회. C2(Llama 8B Q8_0): f16-f16·q4_0-q4_0 × S1·S3(C2의 과제) × 길이 2K·8K = 8회. 결과: `results/run1/dry_run_C3/`, `results/run1/dry_run_C2/` (모델마다 폴더가 따로라 `job_meta.json`도 모델마다).
- 기대하는 요약표: 모든 조건 `status ok`, `ctx 131072`, `valid 6/6`(C2는 `4/4`), `invalid 0`, `K/V in log`가 조건과 같음(예: `q4_0/f16`), `fallback no`. C3은 KV 캐시가 두 개라도 `f16/f16`처럼 한 쌍으로 나온다.
- dry-run이 알려 주는 속도도 집에서 일정을 계산할 때 쓴다 (8-2단계).
- **C3(Gemma)에서 빠른 주의 연산(FlashAttention)이 안 되면 멈춘다.** Gemma(머리 크기 256)의 커널이 V100에서 지원되지 않을 수 있다 (설계 12-A). C3 조건의 `status`가 `error`이거나 `kv_mismatch`면 더 진행하지 않고 8-2단계처럼 묶어서 집으로 보낸다. 집에서 Gemma를 다른 모델로 바꿀지, C3를 뺄지 정한다.
- 첫 C1 실행의 `--capture-fallback (C1 q5_1-q5_1)` 부분에는 V100에서 `no line matched FALLBACK_RE (a CPU build, a build that has this K/V kernel, or a changed warning text): send this log home`가 나오는 것이 **정상**이다. V100에서 Llama(C1·C2, GQA 4)는 대체 경고를 내는 벡터 커널을 쓰지 않기 때문이다 (llama.cpp b12342: V100에서 벡터 커널은 Q 열 수 × GQA ≤ 2일 때만 쓰이므로, Gemma(GQA 2)의 생성 단계에서만 쓰일 수 있다). 그 로그는 8단계 묶음으로 집에 간다. 대체 경고 줄(예: `... converting K and V to f16 instead (slow)`)로 본 실험의 대체 경고 감지(`FALLBACK_RE`)를 좁히는 일은 **C3(Gemma) dry-run에서 그런 경고가 나왔을 때만** 집에서 한다.
- 결과 해석 메모: V100에서는 모든 KV 형식에서 K·V를 **저장은 양자화된 그대로** 하고, **계산할 때만 임시로 f16으로 바꿔** 한다 (TILE·MMA 커널). 그래서 메모리 측정은 그대로 유효하고, 보고서에는 "저장만 양자화, 계산은 f16 변환"으로 적는다.
- 섞은 조건(`q4_0-f16`, `f16-q4_0`, `q8_0-q4_0`)이 `kv_mismatch`면 빌드에 그 조합이 빠진 것이다 → `CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh --clean`으로 다시 빌드한 뒤, 이전 시험 결과를 옮기고(`mv results/run1/dry_run results/run1/dry_run.old`; C3·C2면 `dry_run_C3`·`dry_run_C2`도 같은 식으로) 6단계를 다시 한다. 옮기지 않으면 "was started with a different build_options" 메시지로 실행을 거부한다.
- `status`가 `oom`이면(서버가 131,072로 켜지지 않았거나 처리 중에 메모리가 모자람) 32 GB 쌍에서는 예상 밖이다. **멈추고** 집으로 보낸다 (문제 해결 절의 "메모리 부족"). 서버 최대 길이를 줄여서 재는 일은 없다 (9단계).
- `status error`이고 `detail`이 `n_ctx mismatch`면 서버가 요청한 길이(131,072)보다 짧은 슬롯으로 켜진 것이다 (문제 해결 절).

---

## 7단계: 베끼기 능력 확인 `copy-check`
```bash
$ python -m memcliff copy-check --gpus 0,1
```
- C1, f16-f16, 길이 2K, S1·S2·S3·S3c × 위치 5 × 반복 5 = 100회.
- 기대: 종류마다 `25/25`(또는 `24/25`) `pass`, 마지막에 `copy check PASSED`.
- **S3가 FAIL이면 멈춘다.** 해시 길이를 다시 정해야 한다 (설계 6-5). 8-2단계처럼 묶어서 집으로 보낸다.

---

## 8단계: 배치 점검, 그리고 집으로 보내기 (여기서 멈춤)

### 8-1. 긴 요청 배치 점검 `placement-check` (두 쌍 모두)
가장 큰 조건(C2 Llama 8B Q8_0, f16-f16, 129,024토큰)을 각 쌍에서 실제로 처리하며 0.2초 간격으로 GPU별 메모리를 잰다. `-ts 1,1`은 층 수만 반씩 나누므로 카드별 메모리가 반반이라는 보장이 없기 때문이다. 여기서 잰 읽기 속도로 집에서 전체 일정을 다시 계산한다.
```bash
$ python -m memcliff placement-check --combo C2 --kv f16-f16 --length 129024 --gpus 0,1 --port 8090
$ python -m memcliff placement-check --combo C2 --kv f16-f16 --length 129024 --gpus 2,3 --port 8091
$ python -m memcliff placement-check --combo C1 --kv q4_0-q4_0 --gpus 0,1 --port 8090
```
- 한 줄씩 차례로 한다. 줄마다 그 모델의 과제로 위치 0.5, 반복 0의 시도를 처리한다: C2 줄은 S1·S3 두 시도(C2의 과제), C1 줄은 S1·S2·S3 세 시도.
- 셋째 줄은 4비트 KV(C1 q4_0-q4_0)의 129,024토큰 읽기 속도를 쌍 A에서 잰다 (양자화 KV는 f16과 속도가 다를 수 있어 일정 계산에 쓴다). 길이는 기본값 129,024다.
- 결과 폴더: `results/run1/placement_C2_gpus0-1/`, `results/run1/placement_C2_gpus2-3/`, `results/run1/placement_C1_gpus0-1/`. 각각 `placement.json`이 생긴다.
- `trials:` 표의 `seconds`(한 시도의 읽기 시간)가 900초를 넘으면 집에서 본 실행의 요청 시간 제한(`--request-timeout`, 기본 1,800초)을 올려 알려 준다 (8-3단계).
- 화면: `GPU memory (MiB):` 표(`gpu`, `name`, `total`, `first`, `peak`, `headroom`)와 `trials:` 표(`scenario`, `tokens`, `tokens/s`, `seconds`, `valid`, `correct`).
- 통과(종료 코드 0)면 마지막 줄이 `placement check OK: send results/run1/placement_C2_gpus0-1/placement.json home (its speeds set the schedule)`다 (쌍 B는 `placement_C2_gpus2-3`, 셋째 줄은 `placement_C1_gpus0-1/placement.json`). 통과 조건: 조건이 `ok`, 모든 시도가 유효, 카드마다 최대 사용 때도 1,024 MiB 이상 남음.
- 실패(종료 코드 1, `echo $?`로 `1`)면 그 이유가 담긴 `error:` 줄들(여유가 모자란 GPU 번호, 메모리 부족 길이, 유효하지 않은 시도)과 마지막 `error: placement check FAILED: stop here and send placement.json home (...)`이 나온다. **실패하면 멈춘다.** 9단계로 가지 않고 8-2단계로 묶어서 집으로 보낸다.
- `warning: N GPU memory row(s) in ... could not be read (cut off when the sampler stopped) and were left out; placement.json counts them as bad_rows`: GPU 기록을 끌 때 마지막 줄이 잘린 것이다. `placement.json`에 `bad_rows`가 0보다 커도 `ok: true`면 정상이다. 어느 쪽이든 `placement.json`을 집으로 보낸다.

### 8-2. 묶어서 집으로 보내기
```bash
$ python -m memcliff bundle --with-tasks
```
- `wrote memcliff_run1.tar.gz (... MiB, 3 task manifests, N task files)`와 `sha256 <값>`이 나온다. `--with-tasks`는 과제 파일까지 넣는다 (집에서 채점할 때 필요; **처음 한 번만**, 과제는 바뀌지 않는다). dry-run·copy-check·배치 점검 폴더가 모두 들어간다.
- 집 Windows PowerShell에서 가져온다:
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run1.tar.gz .
PS> Get-FileHash memcliff_run1.tar.gz -Algorithm SHA256
```
  `Get-FileHash`의 값(대문자)이 서버에서 나온 sha256과 같은지 본다 (대소문자는 무시).
- 함께 보낼 메모: 0단계 결과(uuid 줄, `-lms 200`의 간격, `df -T`의 종류), 6단계의 CUDA 장치 줄, 단계마다의 요약표.
- 집에서 할 일: dry-run·copy-check·배치 점검 결과 확인, C3에서 대체 경고 줄이 나왔으면 그 줄로 `FALLBACK_RE`를 좁혀 커밋(사전 분석 계획의 변경 기록에 적음), 필요하면 해시 길이 재결정, **배치 점검·dry-run의 속도로 일정을 다시 계산**(필요하면 `--request-timeout` 값도). 일정은 핵심 단계(9단계), 메모리 곡선(10단계), 재현성 확인(11단계)의 시간이다 (계획은 72시간 안쪽, 80시간 상한은 추가 단계만 자른다; C1 메모리 곡선과 한 장 재현성은 쌍 B의 남는 시간에 들어간다). 추가 단계(12단계)의 목록은 11단계 뒤에 남은 시간으로 정한다.

### 8-3. 집에서 "진행"과 일정이 오면
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
$ git log -1 --oneline                  # 집에서 알려 준 커밋
$ python -m pytest -q
$ python -m memcliff check --gpus 0,1   # 바뀐 커밋으로 env-<시각>.json을 새로 남김
```
- `git pull`로 과제 생성기 버전이 올라간 경우에만 5단계를 `--force`로 다시 한다 (집에서 알려 준다. 잊으면 9단계 명령이 `... were built by an older generator ...`로 거부한다).
- 이 단계 뒤의 첫 `run`이 만드는 `results/run1/phase1/job_meta.json`의 커밋이 **사전 분석 계획에 고정된 코드 버전**이다.
- 집에서 요청 시간 제한을 알려 주면(예: `--request-timeout 3600`) 9·11·12단계의 `run`·`rerun-subset` 명령에서 `--port`(또는 `--gpus`) 뒤, `2>&1 | tee ...` 앞에 붙인다 (예: `... --gpus 0,1 --port 8090 --request-timeout 3600 2>&1 | tee ...`). 알려 주지 않으면 붙이지 않는다 (기본 1,800초).
- **9단계를 시작한 뒤에는 단계 사이에도 `git pull`을 하지 않는다** (집에서 고친 코드를 받으라고 할 때만). 받으라고 하면: 도는 명령을 멈추고(Ctrl-C 또는 `kill -INT`), `git pull`, `python -m pytest -q` 뒤 **같은 명령을 다시 실행하면 이어서 돈다**. 그때 아래 경고가 한 줄 나오는 것은 정상이고, 그 뒤의 시도 기록과 상태 줄에는 새 커밋(`repo_commit`)이 남는다:
```text
warning: results/run1/phase1 was started at commit 6175ebd and is resumed at commit 9c0ffee (git pull?); it goes on: the records written from now on carry repo_commit 9c0ffee
```
  과제·llama-server·빌드·모델·환경 변수·GPU 수나 종류가 바뀌었으면 여전히 이어서 실행되지 않는다 (`... was started with a different ...`).

---

## 9단계: 핵심 단계 — 두 쌍 동시에
사전 분석 계획(`docs/preregistration.md`)이 커밋돼 있고 바뀌지 않았을 때만 실행된다. 두 쌍이 같은 `--run-id`(`run1`)에 서로 다른 결과 폴더(`phase<N>`)를 쓴다. 쌍마다 단계 목록을 `run --phases` **한 명령**으로 돌린다. 명령은 목록의 단계를 적힌 순서대로 하나씩, `run --phase N`을 따로 칠 때와 똑같이 돌린다 (단계마다 자기 결과 폴더·잠금·`job_meta.json`). 단계 사이에 GPU가 놀지 않는다.

| 쌍 | 명령에 붙이는 것 | 단계 (차례로) |
| --- | --- | --- |
| A | `--phases 1 --gpus 0,1 --port 8090` | 1 |
| B | `--phases 2,3 --gpus 2,3 --port 8091` | 2 → 3 |

| 단계 | 내용 | 시도 수 | 쌍 |
| --- | --- | --- | --- |
| 1 | C1 f16-f16 → q4_0-q4_0 × S1·S2·S3·S3c (H1·H2·H3) | 1,600 | A |
| 2 | C1 q8_0-q8_0 × S1·S2·S3·S3c (8비트 판정) | 800 | B |
| 3 | C1 q4_0-f16 → f16-q4_0 × S3 (H4) | 400 | B |

- 시간: 핵심 단계의 어림은 속도에 따라 약 22~58시간이다. 8-3단계에서 집이 보내 준 일정을 따른다.
- 전체 실험(8-1단계부터 12단계까지)의 계획은 72시간 안쪽이다. 핵심 단계, 메모리 곡선(10단계), 재현성 확인(11단계)을 먼저 하고, 남은 시간에 추가 단계(12단계)를 한다.
- **80시간 규칙**: 핵심 단계(1·2·3), C1 메모리 곡선(10단계), 재현성 확인(11단계의 한 장 q4_0-q4_0, 같은 쌍 f16-f16)은 80시간을 넘더라도 끝까지 돌린다 (느린 경우의 어림: 초당 300토큰에서 약 71시간). **80시간 상한은 추가 단계(4~9)만 자른다** (12단계).
- 쌍 B(단계 2·3, 1,200회)는 쌍 A(단계 1, 1,600회)보다 먼저 끝난다. C1 메모리 곡선(10단계)과 한 장 재현성 q4_0-q4_0(11단계)은 쌍 A가 단계 1을 도는 동안 **쌍 B의 남는 시간**에 GPU 2·3에서 돌므로 72시간 계획에 시간을 더하지 않는다. 쌍 A가 끝난 뒤에 더해지는 것은 같은 쌍 재현성 f16-f16 120회(11단계)뿐이다.
- 한 쌍이 먼저 끝나도 다른 쌍의 단계를 가져오지 않는다. 쌍 B가 끝나면(창 B의 단계별 요약 줄이 나오고 확인 1~3번이 맞으면) 쌍 A를 기다리지 않고 10단계와 11단계의 GPU 2·3 명령을 바로 시작한다.

시작 전에 `nvidia-smi`로 네 GPU 모두 다른 사람의 프로세스가 없는지 본다. 그다음 tmux:
```bash
$ tmux new -s memcliff
```
**창 A** (tmux의 첫 창, 번호 0):
```bash
$ cd ~/memory-cliff && conda activate "$PWD/.venv" && unset CUDA_VISIBLE_DEVICES && export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
$ python -m memcliff run --phases 1 --gpus 0,1 --port 8090 2>&1 | tee -ai results/run1/console_core_A.log
```
`Ctrl-b c`로 새 창을 연다. **창 B** (번호 1):
```bash
$ cd ~/memory-cliff && conda activate "$PWD/.venv" && unset CUDA_VISIBLE_DEVICES && export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
$ python -m memcliff run --phases 2,3 --gpus 2,3 --port 8091 2>&1 | tee -ai results/run1/console_core_B.log
```
- `Ctrl-b 0`·`Ctrl-b 1`: 창 A·B로 옮긴다. `Ctrl-b d`: tmux에서 나온다 (둘 다 계속 돈다). 다시 볼 때 `tmux attach -t memcliff`.
- `tee -ai`: 화면과 로그 파일(쌍마다 따로)에 함께 쓴다. `-i` 덕분에 Ctrl-C에도 tee는 꺼지지 않아 마지막 메시지까지 로그에 남는다.
- 창 B의 명령은 단계 2가 끝나면(그 단계의 요약표가 나오면) 바로 단계 3을 시작한다. 단계를 따로 칠 일은 없다.
- 한 단계가 `oom`·`error`·`kv_mismatch`로 끝나도, 그 단계를 시작하지 못해도 명령은 목록의 다음 단계로 간다. 확인(아래)은 명령이 끝난 뒤 한다. Ctrl-C나 `kill -INT`는 목록 전체를 멈춘다.
- 명령이 끝나면 단계마다 한 줄씩 요약이 나온다 (예: 창 B):
```text
summary of run --phases 2,3:
  phase 2: ok
  phase 3: ok
```
  `ok`가 아닌 줄: `not ok: C1 q4_0-f16 kv_mismatch`(그 단계에 `ok`가 아닌 조건이 있음. 아래 확인 1~3번), `did not run: ...`(그 단계를 시작하지 못함. 그 이유와 위의 `error:` 줄을 본다), `stopped: ...`(그 단계를 돌리던 중 멈춤. 끝난 조건의 기록은 그대로다. 그 이유와 위의 `error:` 줄을 본다), `could not check: ...`(그 단계가 다 끝났는지 확인하지 못해 돌리지 않음. 위의 `error: phase N: could not check whether it is complete: ...` 줄이 가리키는 파일을 확인한다), `interrupted`·`not started`(멈춘 경우). `already complete`는 이미 다 잰 단계를 건너뛴 것으로 정상이다.
- **같은 명령을 다시 실행하면 이어서 돈다**: 다 잰 단계는 `phase 2: already complete (800 trials recorded in results/run1/phase2); skipped`처럼 건너뛰고, 멈춘 단계는 남은 시도부터 한다.
- 두 창의 목록에 같은 단계가 들어가면 나중 창은 그 단계를 시작하지 않고 다음 단계로 간다 (요약 줄 `phase 2: did not run: another memcliff command is writing ...`):
```text
error: another memcliff command is writing results/run1/phase2 (the same phase on both pairs?); nothing was started here
```
  위 표의 쌍 배정을 지킨다.

tmux가 없으면 `nohup`으로 (셸 설정 줄을 친 셸에서):
```bash
$ nohup python -m memcliff run --phases 1 --gpus 0,1 --port 8090 >> results/run1/console_core_A.log 2>&1 &
$ nohup python -m memcliff run --phases 2,3 --gpus 2,3 --port 8091 >> results/run1/console_core_B.log 2>&1 &
$ tail -f results/run1/console_core_A.log      # 보기만; Ctrl-C는 tail만 멈춘다
```

**뒤에서 도는 실행을 멈추려면** (Ctrl-C를 누를 화면이 없을 때):
```bash
$ pgrep -u "$USER" -fa "memcliff run"           # 왼쪽 숫자가 pid. 뒤의 --phases/--gpus로 어느 쌍인지 본다
$ kill -INT <pid>                               # Ctrl-C와 같다: llama-server와 GPU 기록을 끄고 목록 전체를 멈춘다
$ tail -3 results/run1/console_core_A.log       # "error: interrupted; run the same command again to resume (recorded trials are skipped)"
```
- `kill <pid>`(TERM)도 같게 멈춘다. `kill -9`는 쓰지 않는다 (llama-server가 남는다).
- llama-server가 남았으면 **그 쌍의 포트로만** 끈다. 두 쌍이 동시에 돌므로 포트 없이 끄면 다른 쌍의 서버까지 꺼진다:
```bash
$ pgrep -u "$USER" -fa llama-server             # 줄마다 --port 8090(쌍 A) 또는 --port 8091(쌍 B)이 보인다
$ pkill -u "$USER" -f "llama-server.*--port 8090"   # 쌍 A의 서버만. 쌍 B면 8091 (10·11단계의 GPU 2·3은 8092·8093)
```
- 다시 시작할 때는 같은 명령을 다시 실행한다 (기록된 시도와 다 잰 단계는 건너뜀).
- tmux·nohup 없이 그냥 띄운 실행은 터미널이 닫히면 같은 방식으로 멈춘다.

화면에 나오는 것:
- 처음에 `run --phases 1: one phase after the other in results/run1`, 이어서 단계마다 `phase 1: C1 (llama31-8b-q4km) x f16-f16, q4_0-q4_0 x S1, S2, S3, S3c`.
- 조건마다 `[C1 f16-f16] 800 of 800 trials to run` → `starting llama-server f16-f16 ctx 131072` → 10회마다 `[C1 f16-f16] trial 10/800, 3.2 min` → `[C1 f16-f16] ok (ctx 131072, ... min)`.
- 단계마다 끝에 요약표 (`condition`, `status`, `ctx`, `valid`, `invalid`, `K/V in log`, `fallback`, `oom_lengths`, `log`). 목록이 다 끝나면 위의 단계별 요약 줄.
- 조건마다 `results/run1/phase1/status.jsonl`에 한 줄: `{"phase": 1, "combo": "C1", "kv": "f16-f16", "status": "ok", "ctx_used": 131072, "oom_lengths": [], "shared_gpu": false, "gpus": [0, 1], "log": "...", "repo_commit": "6175ebd", "ts": "..."}`. 시도마다의 기록(`answers_*.jsonl`)에는 그 시도를 처리한 서버 크기 `ctx`와 코드 커밋 `repo_commit`(짧은 커밋, 고친 파일이 있으면 `-dirty`)이 들어간다.
- 결과 폴더를 처음 시작할 때 `job_meta.json`(과제 sha256, 저장소 커밋, llama-server 버전, 빌드 옵션, 모델 파일, 환경 변수, GPU 번호·이름·uuid, 요청 시간 제한)이 생긴다.
- 결과 폴더의 `.lock` 파일은 정상이다. 명령이 그 폴더를 쓰는 동안 잡는 잠금이고, 명령이 어떻게 끝나든 풀린다. 명령이 도는 동안 지우지 않는다. `.lock`만 있는 결과 폴더(시작 준비 중에 멈춘 명령)도 해가 없다.

**명령이 끝날 때마다 (그리고 아침마다) 확인:**
1. 단계별 요약 줄이 모두 `ok`(또는 `already complete`)이고, 단계마다의 요약표의 `status`가 모두 `ok`. `error`면 문제 해결 절의 `status: "error"`를, `oom`이면 아래 2번을, `kv_mismatch`면 아래 3번을 본다. `did not run: ...`·`stopped: ...`·`could not check: ...`이면 그 이유를 고친 뒤 같은 명령을 다시 실행한다 (다 잰 단계는 건너뛴다).
2. **`status`가 `oom`인 조건이 없고, `ctx`가 모두 `131072`이고 `oom_lengths`가 `-`.** 상태 줄로도 확인할 수 있다 (아무것도 나오지 않아야 한다. `"status": "error"` 줄이 나오면 1번으로):
```bash
$ grep -h -v '"ctx_used": 131072, "oom_lengths": \[\]' results/run1/phase*/status.jsonl
```
   실행 중에 `out of memory at ctx 131072`나 `llama-server ran out of memory during the run at ctx 131072`가 보이면, 그 조건은 그 자리에서 `oom`으로 끝나고 명령은 다음 조건·단계로 넘어간다. 그때까지 131,072로 잰 시도 기록은 그대로 남는다. 명령이 끝나면 문제 해결 절의 "메모리 부족"대로 한다 (그 쌍은 다음 단계(10단계)로 가지 않고 집에 연락).
3. `STOP: kv_mismatch in ...`이 없음 (아래).

**서버 최대 길이는 131,072 하나다.** 메모리가 모자라면 그 조건은 `status: "oom"`으로 끝나고, 더 작은 서버로는 아무것도 재지 않는다. 줄인 크기로 잰 시도는 131,072로 잰 다른 조건의 시도와 짝지을 수 없어서(사전 분석 계획 4-1), 예를 들어 f16-f16이 줄어들면 H2를 평가할 수 없게 되기 때문이다. 같은 명령을 다시 실행하면 그 조건의 남은 시도를 다시 131,072로 시도한다 (메모리 부족은 "다시 시도할 일"이지 결과가 아니다). 예전의 줄이기를 켜는 `--allow-reduced-ctx`와 그것과만 쓰는 `--retry-oom`은 **이 순서서에서 쓰지 않는다.**

**`kv_mismatch`가 나오면 그 쌍은 이 명령이 끝난 뒤 멈춘다.** 그 단계의 요약표 아래에 `STOP: kv_mismatch in ...`이 나오고, 명령은 목록의 다음 단계로 넘어가 끝까지 돈다 (다른 조건의 기록은 그대로 쓰인다). 명령이 끝나면 같은 명령을 다시 실행하지 말고, 다음 단계(10단계)로도 가지 말고, 결과를 묶어(`bundle`) 집으로 보낸다. 그 조건은 **그 결과 폴더**(예: `run1/phase2`)에서 제외되고 (같은 조건의 다른 단계 결과는 그대로 쓰인다), 빌드를 고친 뒤 집에서 알려 주는 **새 `--run-id`**(예: `--run-id run2`)로 그 단계를 다시 잰다. 집에서 계속하라고 한 뒤 다른 단계에서 같은 조건을 돌리면 `warning: ... another job folder of this --run-id has a kv_mismatch line ...`이 나오지만 그대로 진행된다.

매일 아침(또는 명령이 끝날 때마다) 결과를 묶어 집으로 보낸다 (두 쌍이 도는 중에도 된다):
```bash
$ python -m memcliff bundle          # 과제 파일은 8단계에서 이미 보냈으므로 --with-tasks 없이
```

---

## 10단계: 메모리 곡선 `memory-curve` C1 (쌍 B가 끝나면 GPU 2에서)
쌍 B의 핵심 단계(9단계 창 B)가 끝나면 쌍 A를 기다리지 않고 바로 시작한다. 11단계의 한 장 재현성(GPU 3)과 **동시에** 돈다. GPU 한 장(GPU 2)으로 잰다. "8·12·16 GB 개인 GPU에 들어가는 길이"는 한 장 기준이어야 맞기 때문이다 (설계 12-A). 다른 GPU 프로세스가 GPU 2에 있으면 실행을 거부한다. 9단계의 창 B(셸 설정 줄을 이미 친 창)에서:
```bash
$ python -m memcliff memory-curve --combo C1 --gpu 2 --port 8092
```
- `--port 8092`: 쌍 A가 아직 8090을 쓰고 있고(기본 포트도 8090), 11단계의 GPU 3이 8093을 쓰기 때문이다.
- 곡선은 **고른 GPU(GPU 2)만** 읽고, 다른 GPU 프로세스도 GPU 2에서만 찾는다. 그래서 GPU 0·1(쌍 A)과 GPU 3(11단계)에서 다른 실험이 돌아도 값이 섞이지 않고 거부되지도 않는다.
- 여기서는 **C1만** 잰다. C2·C3 곡선은 그 모델의 추가 단계(C3은 단계 4, C2는 단계 6)를 돌릴 때만, 12단계에서 집이 알려 준 대로 잰다.
- 점: KV 조건(C1 6개, C2·C3는 f16-f16·q4_0-q4_0 2개) × 서버 최대 길이 8단계(4,096 · 6,144 · 10,240 · 18,432 · 34,816 · 67,584 · 100,352 · 131,072). 서버가 뜬 점마다 **그 길이의 실제 과제 하나**(S1, 문서 길이 = ctx − 2,048, 위치 0.5, 반복 0)를 처리하며 0.2초 간격으로 GPU 2의 메모리를 기록하고 그 최대치를 남긴다. 그래서 5단계의 과제 파일이 있어야 한다 (없으면 `... run gen-tasks first`로 멈춘다).
- 시간: C1 곡선은 몇 시간 안쪽이다 (어림; 집에서 다시 계산한 일정이 더 정확하다). 쌍 A가 단계 1을 도는 동안의 남는 시간에 들어간다 (9단계). tmux 안에서 한다.
- 처음 줄: `memory-curve: C1 x f16-f16, ... x ctx 4096, ..., 131072 on GPU 2, one S1 task of ctx - 2048 tokens per point -> results/run1/memory/C1.jsonl`.
- 끝에 표: `kv`, `ctx`, `status`, `idle MiB`, `loaded MiB`, `peak MiB`, `long`, `long s`, `KV MiB`, `GPU compute MiB`, `host compute MiB`. 큰 ctx에서 `status`나 `long`이 `oom`인 것은 정상이다 (16 GB 한 장에 들어가지 않음).
- **`status`나 `long` 열에 `error`가 있으면** 명령이 종료 코드 1로 끝난다 (`echo $?` → `1`). **같은 명령을 한 번 다시 실행한다**: 곡선은 이어서 잰다 (아래). 다시 해도 `error`가 남거나, `kv_mismatch`가 있으면 **멈추고** 다음 조합으로 가지 않는다. 결과를 묶어 집으로 보낸다.
- GPU 메모리 읽기(`nvidia-smi`)가 실패하거나 멈추면 1초 간격으로 세 번 더 읽는다. 그래도 안 되면 그 점만 `error`로 남기고 다음 점으로 간다 (곡선 전체가 멈추지 않는다). 그때 나오는 줄 (예):
```text
warning: C1 f16-f16 ctx 4096: nvidia-smi could not read the GPU memory, also after 3 retries 1 s apart: TimeoutExpired: Command 'nvidia-smi' timed out after 30 seconds; this point is recorded as "error" and the curve goes on (run the same command again to measure the point again)
```
- 결과: `results/run1/memory/<조합>.jsonl`, `memory/job_meta_<조합>.json`(버전, 곡선 전후의 다른 GPU 프로세스, 이어서 잰 경우 `resumes`), `memory/logs/<조합>/`(서버 로그와 점마다의 GPU 기록 `*.gpu.csv`; 다시 잰 점은 `.1.log`처럼 번호가 붙고 앞의 것도 남는다).
- `--gpu 2`를 빠뜨리면 `several GPUs are visible: pass --gpu, e.g. --gpu 0 ...`로 멈춘다 (메시지의 `0`은 예일 뿐, 이 순서서는 GPU 2).
- `--port 8092`를 빠뜨리면 쌍 A가 쓰는 8090에 서버를 띄우려다 포트가 사용 중이라며 멈춘다. 같은 명령에 `--port 8092`를 붙여 다시 실행한다.
- **곡선은 이어서 잰다.** 중간에 끊긴 곡선(Ctrl-C, 접속 끊김)이나 `error` 점이 있는 곡선은 같은 명령을 다시 실행한다. 이미 `ok`·`oom`·`kv_mismatch`로 기록되고 긴 요청이 `error`로 끝나지 않은 점은 건너뛰고, 나머지 점(`error` 점, 긴 요청이 `error`인 점)과 아직 없는 점만 잰다. 처음에 `resuming results/run1/memory/C1.jsonl: points recorded "ok", "oom" or "kv_mismatch" whose long request did not end in "error" are kept; the others are measured`가 나온다. 이어서 잴 때 llama-server·빌드·모델·과제·환경 변수·GPU가 처음과 다르면 `... was started with a different ... move the curve, its job_meta and its logs aside to measure C1 again ...`로 거부한다 (커밋만 다르면 경고 한 줄 뒤 이어서 잰다).
- **처음부터 다시 재야 하는 곡선**(위처럼 거부되었거나 집에서 지시한 경우)만 그 조합의 곡선 파일, **짝인 `job_meta_<조합>.json`**, 로그 폴더를 함께 옮긴 뒤 같은 명령을 실행한다. 분석은 `memory/<조합>.jsonl`만 읽으므로 옮긴 파일은 쓰이지 않는다. C1의 예:
```bash
$ D=results/run1/memory/aborted-$(date -u +%Y%m%dT%H%M%SZ)
$ mkdir -p $D && mv results/run1/memory/C1.jsonl results/run1/memory/job_meta_C1.json results/run1/memory/logs/C1 $D/
$ python -m memcliff memory-curve --combo C1 --gpu 2 --port 8092
```
  (C2·C3면 세 이름의 `C1`을 바꾸고, GPU와 포트는 12단계에서 집이 알려 준 것을 쓴다. `logs/C1`이 없다는 메시지는 무시해도 된다.)
- 다른 GPU 프로세스 때문에 거부되면 그 프로세스가 끝나기를 기다린다. 집과 상의해 어쩔 수 없이 `--allow-shared`로 재면 점마다 `shared_gpu`가 기록되고, 그 점에서 나온 값은 분석에서 따로 표시된다.

---

## 11단계: 재현성 확인 `rerun-subset` (한 장은 10단계와 동시에 GPU 3, 같은 쌍은 쌍 A가 끝나면)
C1 × S1~S3 × 반복 0 × 모든 위치·길이, 조건마다 120회. 두 명령은 서로 다른 GPU에서, 다른 때에 시작한다.

**쌍 B가 끝나면, 10단계와 동시에 GPU 3에서** (한 장 대 쌍 비교). `Ctrl-b c`로 새 창(번호 2)을 열고 셸 설정 줄(1단계 끝)을 친 뒤:
```bash
$ python -m memcliff rerun-subset --kvs q4_0-q4_0 --gpus 3 --port 8093 2>&1 | tee -ai results/run1/console_rerun_1gpu.log
```
- q4_0-q4_0 120회를 **GPU 한 장**(GPU 3)으로 돌린다 → `results/run1/rerun_1gpu/` (두 장으로 나눈 결과가 한 장에도 맞는지, 설계 12-C). `--gpus 3`처럼 한 장을 주면 결과 폴더가 `rerun_1gpu`가 된다.
- `--port 8093`: 쌍 A가 8090을, 10단계의 메모리 곡선이 8092를 쓰기 때문이다.

**쌍 A가 끝나면 GPU 0·1에서** (같은 쌍 재현성). 9단계의 창 A에서:
```bash
$ python -m memcliff rerun-subset --kvs f16-f16 --gpus 0,1 --port 8090 2>&1 | tee -ai results/run1/console_rerun.log
```
- f16-f16 120회를 단계 1과 같은 GPU 쌍으로 다시 돌린다 → `results/run1/rerun/` (재현성).
- 쌍 A가 9단계에서 `oom`이나 `kv_mismatch`로 멈췄으면 이 명령도 치지 않는다 (9단계의 확인).

- 두 명령 모두 9단계처럼 요약표의 `status`(`oom` 없음), `ctx`, `STOP: kv_mismatch`를 확인한다.
- 10단계의 곡선과 이 두 명령이 **모두 끝나면 멈춘다.** 결과를 묶어(`python -m memcliff bundle`) 집으로 보내고, 8-1단계 배치 점검을 시작한 시각부터 지금까지 걸린 시간을 함께 적어 보낸다. 집에서 추가 단계의 목록을 받은 뒤 12단계로 간다.

---

## 12단계: 추가 단계 — 남은 시간만큼 (집에서 받은 목록)
10단계 메모리 곡선과 11단계 재현성 확인이 끝난 뒤, 집에서 남은 시간으로 정해 준 추가 단계를 따로 돌린다. 목록에 단계 4(C3)나 단계 6(C2)이 있으면 그 모델의 메모리 곡선도 이때 잰다: 집이 GPU 한 장과 포트를 함께 알려 준다 (예: `memory-curve --combo C3 --gpu 2 --port 8092`, 그 GPU에서 추가 단계가 돌지 않을 때). 그 밖의 C2·C3 곡선은 재지 않는다.

| 단계 | 내용 | 시도 수 |
| --- | --- | --- |
| 4 | C3 Gemma f16-f16 → q4_0-q4_0 × S3 (H8) | 400 |
| 5 | C1 f16-f16 → q4_0-q4_0 × S6 (로그) | 400 |
| 6 | C2 Llama 8비트 f16-f16 → q4_0-q4_0 × S3 | 400 |
| 7 | C1 q8_0-q4_0 × S3 | 200 |
| 8 | C1 q4_0-f16 → f16-q4_0 × S1·S2 | 800 |
| 9 | C3 Gemma f16-f16 → q4_0-q4_0 × S1·S2 | 800 |

- 집에서 하는 일: 추가 단계는 정해진 순서 4 → 5 → 6 → 7 → 8 → 9로, 앞에서부터 남은 시간에 들어가는 데까지 넣는다 (사전 분석 계획 1-3). 남은 시간은 계획 72시간에서 그때까지 걸린 시간을 뺀 것이다 (80시간 상한은 추가 단계만 자른다). 그때까지 나온 결과는 이 결정에 쓰지 않는다. 목록을 두 쌍에 나눠 쌍마다 알려 준다.
- 받은 목록을 9단계처럼 tmux 창마다 셸 설정 줄을 친 뒤 한 명령으로 돌린다. 예 (실제 목록은 집에서 받은 것):
```bash
$ python -m memcliff run --phases 4,6 --gpus 0,1 --port 8090 2>&1 | tee -ai results/run1/console_extra_A.log   # 창 A
$ python -m memcliff run --phases 5,7 --gpus 2,3 --port 8091 2>&1 | tee -ai results/run1/console_extra_B.log   # 창 B
```
- 화면, 단계별 요약 줄, 이어서 실행하기, 확인은 9단계와 같다. 집에서 요청 시간 제한을 알려 줬으면 같은 자리에 붙인다 (8-3단계).
- **80시간 상한은 추가 단계(4~9)만 자른다.** 핵심 단계, C1 메모리 곡선, 재현성 확인은 80시간을 넘더라도 끝까지 돌린다 (9단계의 80시간 규칙).
- **80시간이 되면**(8-1단계 배치 점검을 시작한 시각부터 센다) 진행 중인 추가 단계를 멈춘다: 그 쌍의 명령을 `kill -INT <pid>`로 (9단계의 "뒤에서 도는 실행을 멈추려면"; 화면이 있으면 Ctrl-C). 그때까지의 기록은 그대로 쓰인다 (받은 만큼만 실제 시도 수와 함께 기술로 보고). 같은 명령으로 이어서 돌릴 수 있지만 상한을 넘기므로 다시 실행하지 않는다. 멈춘 시각과 단계를 메모해 집으로 보낸다.
- 추가 단계가 다 끝나면 (또는 80시간이 되어 멈추면) 13단계.

## 13단계: 마지막 묶기와 복사
```bash
$ python -m memcliff bundle
```
집 Windows PowerShell에서:
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run1.tar.gz .
PS> Get-FileHash memcliff_run1.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. 서버의 `results/`, `tasks/`, 모델은 분석이 끝날 때까지 지우지 않는다.

---

## 14단계: 사후 탐색 (docs/posthoc_plan.md)
등록된 실험(run1)이 끝난 뒤, 집에서 "진행"을 받으면 한다. 결과를 보고 추가한 **탐색 실험**이다. run1에는 아무것도 쓰지 않고, 새 `--run-id` 세 개에 쓴다. 1차는 단계 10~14를 두 쌍으로 돌린다.

| 단계 | 내용 | 시도 수 | 쌍 | run-id | 회전 |
| --- | --- | --- | --- | --- | --- |
| 11 | C3 Gemma q4_0-f16 → f16-q4_0 × S1 | 400 | A | `run_post` | 켬 |
| 10 | C3 Gemma q8_0-q8_0 × S1 | 200 | A | `run_post` | 켬 |
| 13 | C1 Llama q4_0-q4_0 × S1·S2·S3·S3c | 800 | B | `run_rot` | **끔** |
| 14 | C3 Gemma q4_0-q4_0 × S1 | 200 | B | `run_rot` | **끔** |
| 12 | C3 Gemma f16-f16 → q4_0-q4_0 × S1, 새 과제 `tasks_rep2` | 400 | B | `run_rep2` | 켬 |

- 회전: llama.cpp는 양자화 KV에 회전을 기본으로 쓴다. 환경 변수 `LLAMA_ATTN_ROT_DISABLE=1`이면 끈다. `run`은 단계 13·14를 이 변수가 `1`일 때만, 그 밖의 단계는 변수가 없을 때(또는 `0`)만 시작한다. 맞지 않으면 그 단계를 시작하지 않고(요약 줄 `did not run: ...`) 다음 단계로 간다. 변수를 고친 뒤 같은 명령을 다시 실행한다.
- 이 변수는 **창 B에서만, 단계 13·14와 그 dry-run 동안만** 켠다. 창 A와 셸 설정 파일(`~/.bashrc` 등)에는 넣지 않는다.
- 사후 단계를 `--run-id` 없이(run1로) 돌리면 `phase N is a post-hoc phase (docs/posthoc_plan.md): run it under its own --run-id, not run1`로 시작하지 않는다.
- 과제: 단계 12는 `tasks_rep2`로만, 그 밖의 단계는 원래 `tasks`로만 시작한다. 단계 12를 `--tasks-dir tasks_rep2` 없이 돌리면 `phase 12 runs on the replication task set (seed 20261209, doc_shift 1, docs/posthoc_plan.md), but tasks/gemma3-12b-q4km/manifest.json was built with seed 20261208, doc_shift 0: pass --tasks-dir tasks_rep2`, 다른 단계에 `--tasks-dir tasks_rep2`를 붙이면 `phase N runs on the default task set, but ...: use the default --tasks-dir tasks`로 시작하지 않는다 (요약 줄 `did not run: ...`).

**준비** (셸 설정 줄(1단계 끝)을 친 셸에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
$ python -m pytest -q
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```

**재확인 과제 만들기** (두 창을 시작하기 전에. 새 과제 폴더 `tasks_rep2`, 원래 `tasks/`는 그대로 둔다):
```bash
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261209 --doc-shift 1 --tasks-dir tasks_rep2 --gpus 0,1
```
- 출력 줄 `tasks_rep2/gemma3-12b-q4km/S1.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 값이 아래 집 값과 같아야 한다 (집에서 같은 설정과 실제 토크나이저로 만든 `tasks_rep2`의 값). 다르면 멈추고 출력과 `tasks_rep2/gemma3-12b-q4km/manifest.json`을 집으로 보낸다.

  | 모델 | 과제 폴더 | 시나리오 | sha256 앞 16자리 |
  | --- | --- | --- | --- |
  | `gemma3-12b-q4km` | `tasks_rep2` | S1 | `6584267ac372b6b9` |

- `--tasks-dir tasks_rep2`를 빠뜨리면 `tasks/gemma3-12b-q4km was built with seed 20261208, doc_shift 0; use another --tasks-dir`로 거부된다 (원래 과제는 바뀌지 않는다).

**두 쌍 동시에** (9단계처럼 tmux 창 둘, 창마다 셸 설정 줄부터).

**창 A** (쌍 A, 회전 켬):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff run --phases 11,10 --gpus 0,1 --port 8090 --run-id run_post 2>&1 | tee -ai results/console_post_A.log
```

**창 B** (쌍 B, 회전 끔으로 dry-run과 단계 13·14):
```bash
$ export LLAMA_ATTN_ROT_DISABLE=1
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=1 이어야 한다
$ python -m memcliff dry-run --gpus 2,3 --port 8091 --run-id run_rot
```
- dry-run은 C1의 6조건을 회전 끈 채 돈다 → `results/run_rot/dry_run/`. 요약표는 6단계와 같아야 한다 (`status ok`, `ctx 131072`). 집에서 f16-f16 출력을 run1의 dry-run과 비교한다 (회전은 양자화 KV에만 쓰이므로 같아야 한다).
- `--port 8091`: 창 A가 8090을 쓴다 (dry-run의 기본 포트도 8090).

같은 창에서 회전이 정말 꺼졌는지 서버 로그로 확인한다:
```bash
$ grep -h "attention rotation force disabled" results/run_rot/dry_run/server_logs/*.log | head -2
```
- `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`가 든 줄이 나와야 한다 (llama.cpp b12342가 변수로 회전을 끌 때 쓰는 줄).
- **아무것도 나오지 않으면 회전이 아직 켜져 있다.** 멈추고 단계 13·14를 돌리지 않는다. `echo` 줄의 출력과 `results/run_rot/dry_run/server_logs/`를 집으로 보낸다.

줄이 나왔으면 같은 창에서 단계 13·14:
```bash
$ python -m memcliff run --phases 13,14 --gpus 2,3 --port 8091 --run-id run_rot 2>&1 | tee -ai results/console_rot_B.log
```

창 B의 `run`이 끝나면(단계별 요약 줄 확인 뒤) **같은 창에서 회전을 다시 켜고** 단계 12:
```bash
$ unset LLAMA_ATTN_ROT_DISABLE
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff run --phases 12 --gpus 2,3 --port 8091 --run-id run_rep2 --tasks-dir tasks_rep2 2>&1 | tee -ai results/console_rep2_B.log
```

- 시간 어림: 쌍 A 약 10시간, 쌍 B 약 9시간(단계 13·14) + 6.6시간(단계 12).
- 확인은 9단계와 같다: 단계별 요약 줄이 모두 `ok`, 요약표의 `status`가 모두 `ok`, `ctx`가 모두 `131072`, `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.

**끝나면 묶어서 집으로** (결과 폴더마다):
```bash
$ python -m memcliff bundle --run-id run_post
$ python -m memcliff bundle --run-id run_rot
$ python -m memcliff bundle --run-id run_rep2
```
- `memcliff_run_post.tar.gz`, `memcliff_run_rot.tar.gz`, `memcliff_run_rep2.tar.gz`가 생기고 각각 `sha256 <값>`이 나온다.
- `--tasks-dir tasks_rep2`는 붙이지 않는다. 묶음 안에서는 과제 폴더 이름이 늘 `tasks/`라서, 붙이면 원래 과제의 manifest와 이름이 겹친다. `tasks_rep2`는 집에 이미 있다 (위 표의 값이 집의 `tasks_rep2`에서 나왔다). 같은 과제인지는 sha256으로 본다: 서버의 `gen-tasks` 출력이 표의 값과 같았고, 집의 `analyze-posthoc`는 결과 폴더의 `job_meta.json`에 적힌 과제 sha256을 집의 `tasks_rep2` manifest와 맞대 본다.
- 콘솔 로그(`results/console_*.log`)는 결과 폴더 밖이라 묶음에 들어가지 않는다. 문제가 있었으면 따로 가져간다.

집 Windows PowerShell에서:
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post.tar.gz .
PS> scp cpsgpu:~/memory-cliff/memcliff_run_rot.tar.gz .
PS> scp cpsgpu:~/memory-cliff/memcliff_run_rep2.tar.gz .
PS> Get-FileHash memcliff_run_*.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. 집에서는 `python -m memcliff analyze-posthoc`로 비교한다.

### 2차 (S7, 단계 15·16)
1차의 두 창이 모두 끝나고(묶음을 집으로 보낸 뒤) 집에서 "진행"을 받으면 한다. S7 다중 키(목표 바늘 1개 + 방해 바늘 7개)를 두 창에서 동시에 돌린다. 결과는 1차와 같은 `run_post`에 단계 15·16 폴더로 더해진다. **두 창 모두 회전 켬.**

| 단계 | 내용 | 시도 수 | 창 | run-id | 회전 |
| --- | --- | --- | --- | --- | --- |
| 16 | C3 Gemma f16-f16 → q4_0-q4_0 × S7 | 400 | A | `run_post` | 켬 |
| 15 | C1 Llama f16-f16 → q4_0-q4_0 × S7 | 400 | B | `run_post` | 켬 |

**명령은 한 줄씩 붙여 넣는다** (여러 줄을 한꺼번에 붙여 넣으면 `git pull`이 토큰을 묻는 동안 뒤의 줄이 그 입력으로 먹힌다).

**준비** (셸 설정 줄(1단계 끝)을 친 셸에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
$ python -m pytest -q
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```

**S7 과제 만들기** (두 창을 시작하기 전에, 어떤 `run`도 돌거나 이어지고 있지 않을 때):
```bash
$ python -m memcliff gen-tasks --model-id llama31-8b-q4km --scenarios S7 --gpus 0,1
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S7 --gpus 0,1
```
- 원래 `tasks/`에 `S7.jsonl`만 더하고, 다른 시나리오 파일은 그대로 둔다. `manifest.json`은 그 자리에서 다시 쓰이므로, 1차가 다 끝난 뒤, 단계 15·16을 시작하기 전에만 돌린다.
- `gen-tasks`는 `--scenarios` 없이 돌리지 않는다. `tasks_rep2`(`--tasks-dir tasks_rep2`)에는 2차에서 절대 돌리지 않는다.
- 출력 줄 `tasks/<모델>/S7.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 값이 아래 집 값과 같아야 한다. 다르면 멈추고 출력과 `tasks/<모델>/manifest.json`을 집으로 보낸다.

  | 모델 | 과제 폴더 | 시나리오 | sha256 앞 16자리 |
  | --- | --- | --- | --- |
  | `llama31-8b-q4km` | `tasks` | S7 | `4a4bf8a99b3d19fb` |
  | `gemma3-12b-q4km` | `tasks` | S7 | `f132c9e4109d863b` |

**두 창 동시에** (tmux 창 둘, 창마다 셸 설정 줄부터). 1차에서 창 B는 `LLAMA_ATTN_ROT_DISABLE`를 켰었다. 두 창 모두 `echo`로 변수가 없는지 먼저 본다. `rot=unset`이 아니면 `unset LLAMA_ATTN_ROT_DISABLE`를 치고 다시 본다.

**창 A** (Gemma, 약 6.6시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff run --phases 16 --gpus 0,1 --port 8090 --run-id run_post 2>&1 | tee -ai results/console_post2_A.log
```

**창 B** (Llama, 약 2.8시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff run --phases 15 --gpus 2,3 --port 8091 --run-id run_post 2>&1 | tee -ai results/console_post2_B.log
```

- 확인은 9단계와 같다: 단계별 요약 줄이 모두 `ok`, 요약표의 `status`가 모두 `ok`, `ctx`가 모두 `131072`, `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.

**두 창이 모두 끝나면 묶어서 집으로**:
```bash
$ python -m memcliff bundle --run-id run_post
```
- `memcliff_run_post.tar.gz`를 새로 쓴다(1차 묶음을 덮어쓴다. 단계 10·11 폴더도 다시 들어간다). `sha256 <값>`이 나온다.

집 Windows PowerShell에서 (1차 묶음과 같은 폴더에 받으면 이름이 같은 1차 `memcliff_run_post.tar.gz`를 덮어쓰므로, 새 폴더 `E:\memcliff-results\batch2`를 만들어 그 안에 받는다):
```powershell
PS> mkdir E:\memcliff-results\batch2 -Force
PS> cd E:\memcliff-results\batch2
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post.tar.gz .
PS> Get-FileHash memcliff_run_post.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. 집에서는 `python -m memcliff analyze-posthoc`로 비교한다.

---

## 15단계: 3차 사후 탐색 (docs/posthoc_plan.md)
14단계(1·2차)가 모두 끝나고 묶음을 집으로 보낸 뒤, 집에서 "진행"을 받으면 한다. 새 모델 두 개(C4 Gemma 3 4B, C5 Llama 3.2 3B)와 Gemma 3 12B의 새 재확인 과제 세트 두 개(`tasks_rep3`, `tasks_rep4`)를 두 창에서 동시에 돌린다. 결과는 새 `--run-id` 세 개에만 쓴다. **두 창 모두 회전 켬.**

| 단계 | 내용 | 시도 수 | 창 | run-id | 과제 폴더 |
| --- | --- | --- | --- | --- | --- |
| 19 | C3 Gemma 12B f16-f16 → q4_0-q4_0 × S1 (재확인) | 400 | A | `run_rep3` | `tasks_rep3` |
| 20 | C3 Gemma 12B f16-f16 → q4_0-q4_0 × S1 (재확인) | 400 | A | `run_rep4` | `tasks_rep4` |
| 17 | C4 Gemma 4B f16-f16 → q4_0-q4_0 × S1·S7 | 800 | B | `run_post3` | `tasks` |
| 18 | C5 Llama 3B f16-f16 → q4_0-q4_0 × S1·S7 | 800 | B | `run_post3` | `tasks` |

- 창 B는 단계 17·18이 끝나면 GPU 2·3에서 C4·C5의 메모리 곡선을 GPU 한 장씩 잰다 (`run_post3`).
- `run`은 단계 19를 `tasks_rep3`에서만, 20을 `tasks_rep4`에서만, 17·18을 원래 `tasks`에서만 시작한다 (14단계와 같은 거부 문구, 요약 줄 `did not run: ...`). run1로 돌리거나 회전 변수가 켜져 있어도 시작하지 않는다.

**명령은 한 줄씩 붙여 넣는다** (여러 줄을 한꺼번에 붙여 넣으면 `git pull`이 토큰을 묻는 동안 뒤의 줄이 그 입력으로 먹힌다).

**준비** (셸 설정 줄(1단계 끝)을 친 셸에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
$ python -m pytest -q
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```

**모델 받기** (약 4.5 GB, 2단계와 같은 `~/models`에. `check`보다 먼저: `check`는 이제 C4·C5의 파일도 본다):
```bash
$ cd ~/models
$ curl -fL --retry 3 -O https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf
$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf
$ ls -l ~/models
$ cd ~/memory-cliff
```
- 크기(바이트)가 정확히 같아야 한다: `gemma-3-4b-it-Q4_K_M.gguf` 2,489,757,856, `Llama-3.2-3B-Instruct-Q4_K_M.gguf` 2,019,377,696. 다르거나 받다가 끊겼으면 그 파일을 지우고 같은 줄을 다시 친다.
- 파일 이름은 `memcliff/config.py`의 `COMBOS`(C4, C5)와 정확히 같아야 한다 (위 두 이름).
- 모델 사용 조건(Gemma Terms of Use, Llama 3.2 Community License)을 확인한다.

**환경 점검** (모델 다섯 개의 sha256을 계산하느라 몇 분 걸린다):
```bash
$ python -m memcliff check --gpus 0,1 --run-id run_post3
```
- 마지막 줄 `check OK`. `results/run_post3/env-<UTC 시각>.json`에 새 모델 파일의 sha256이 남는다. `model file missing: ...`이면 위 모델 받기를 다시 본다.

**과제 만들기** (두 창을 시작하기 전에, 어떤 `run`도 돌거나 이어지고 있지 않을 때):
```bash
$ python -m memcliff gen-tasks --model-id gemma3-4b-q4km --scenarios S1,S7 --gpus 0,1
$ date
$ python -m memcliff gen-tasks --model-id llama32-3b-q4km --scenarios S1,S7 --gpus 0,1
$ date
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261210 --doc-shift 2 --tasks-dir tasks_rep3 --gpus 0,1
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S1 --seed 20261211 --doc-shift 3 --tasks-dir tasks_rep4 --gpus 0,1
```
- 앞의 두 줄은 원래 `tasks/`에 새 모델 폴더(`tasks/gemma3-4b-q4km/`, `tasks/llama32-3b-q4km/`)를 만든다. 뒤의 두 줄은 새 과제 폴더 `tasks_rep3`, `tasks_rep4`를 만든다. 원래 `tasks/`의 다른 모델과 `tasks_rep2`는 그대로 둔다.
- `manifest.json`은 그 자리에서 다시 쓰이므로, `gen-tasks`는 어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만 돌린다. `--scenarios` 없이 돌리지 않는다.
- 출력 줄 `<과제 폴더>/<모델>/<S?>.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 값이 아래 집 값과 같아야 한다 (집에서 같은 설정과 실제 토크나이저로 만든 값). 다르면 멈추고 출력과 그 `manifest.json`을 집으로 보낸다.

  | 모델 | 과제 폴더 | 시나리오 | sha256 앞 16자리 |
  | --- | --- | --- | --- |
  | `gemma3-4b-q4km` | `tasks` | S1 | `729b04e7db880e3c` |
  | `gemma3-4b-q4km` | `tasks` | S7 | `3ad1a101788f0681` |
  | `llama32-3b-q4km` | `tasks` | S1 | 만든 날짜에 따라 다름 (비교하지 않음) |
  | `llama32-3b-q4km` | `tasks` | S7 | 만든 날짜에 따라 다름 (비교하지 않음) |
  | `gemma3-12b-q4km` | `tasks_rep3` | S1 | `43120e24f7af93ca` |
  | `gemma3-12b-q4km` | `tasks_rep4` | S1 | `b190cde58e159c53` |

- `llama32-3b-q4km`의 두 값은 만든 날짜에 따라 달라지므로 비교하지 않는다. Llama 3.2의 채팅 틀이 프롬프트에 만든 날짜(`Today Date: ...`)를 넣기 때문이다 (Llama 3.1의 S7도 같았다). `gen-tasks --model-id llama32-3b-q4km` 줄 앞뒤의 `date` 출력 두 개와 두 `sha256` 값을 적어 집으로 보내고 계속한다. 집에서 같은 날짜로 다시 만들어 맞춰 본다.

**두 창 동시에** (tmux 창 둘, 창마다 셸 설정 줄부터). 두 창 모두 `echo`로 회전 변수가 없는지 먼저 본다. `rot=unset`이 아니면 `unset LLAMA_ATTN_ROT_DISABLE`를 치고 다시 본다.

**창 A** (Gemma 12B 재확인, 차례로 두 명령, 모두 약 13시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff run --phases 19 --gpus 0,1 --port 8090 --run-id run_rep3 --tasks-dir tasks_rep3 2>&1 | tee -ai results/console_rep3_A.log
```
- 단계 19(약 6.6시간)가 끝나고 요약 줄을 확인한 뒤, 같은 창에서 단계 20(약 6.6시간). run-id와 과제 폴더가 달라 한 명령으로 묶지 않는다:
```bash
$ python -m memcliff run --phases 20 --gpus 0,1 --port 8090 --run-id run_rep4 --tasks-dir tasks_rep4 2>&1 | tee -ai results/console_rep4_A.log
```

**창 B** (새 모델 C4·C5):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
$ python -m memcliff dry-run --combo C4 --gpus 2,3 --port 8091 --run-id run_post3
$ python -m memcliff dry-run --combo C5 --gpus 2,3 --port 8091 --run-id run_post3
```
- 짧은 시험(합쳐 약 10분): 조합마다 f16-f16·q4_0-q4_0 × S1·S7 × 길이 2K·8K = 8회. 결과: `results/run_post3/dry_run_C4/`, `results/run_post3/dry_run_C5/`.
- 요약표: 모든 조건 `status ok`, `ctx 131072`, `fallback no`. 아니면 멈추고(단계 17·18을 돌리지 않는다) 두 dry-run 폴더를 묶어 집으로 보낸다. 창 A는 그대로 둔다.
- `--port 8091`: 창 A가 8090을 쓴다 (dry-run의 기본 포트도 8090).

두 dry-run이 모두 `ok`이면 같은 창에서 단계 17·18 (작은 모델이라 어림 6~8시간):
```bash
$ python -m memcliff run --phases 17,18 --gpus 2,3 --port 8091 --run-id run_post3 2>&1 | tee -ai results/console_post3_B.log
```

- 확인은 9단계와 같다: 단계별 요약 줄이 모두 `ok`, 요약표의 `status`가 모두 `ok`, `ctx`가 모두 `131072`, `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.

**창 B가 끝나면 메모리 곡선** (GPU 한 장씩, 두 곡선을 동시에. 창 A를 기다리지 않는다). 창 B에서 C4, 새 tmux 창(셸 설정 줄부터, `echo` 확인 뒤)에서 C5:
```bash
$ python -m memcliff memory-curve --combo C4 --gpu 2 --port 8092 --run-id run_post3 2>&1 | tee -ai results/console_mem_C4.log
```
```bash
$ python -m memcliff memory-curve --combo C5 --gpu 3 --port 8093 --run-id run_post3 2>&1 | tee -ai results/console_mem_C5.log
```
- 곡선마다 어림 1시간. 점: f16-f16·q4_0-q4_0 × 서버 최대 길이 8단계, 결과는 `results/run_post3/memory/C4.jsonl`, `C5.jsonl`. 표와 `error`·이어서 재기 규칙은 10단계와 같다.
- `--port 8092`·`8093`: 창 A가 8090을 쓴다. GPU 2·3에 다른 프로세스가 남아 있으면 거부된다 (창 B의 `run`이 다 끝났는지 본다).

**모두 끝나면 묶어서 집으로** (창 A의 단계 20과 두 메모리 곡선이 끝난 뒤):
```bash
$ python -m memcliff bundle --run-id run_post3
$ python -m memcliff bundle --run-id run_rep3
$ python -m memcliff bundle --run-id run_rep4
```
- `memcliff_run_post3.tar.gz`, `memcliff_run_rep3.tar.gz`, `memcliff_run_rep4.tar.gz`가 생기고 각각 `sha256 <값>`이 나온다.
- `--tasks-dir`는 붙이지 않는다 (14단계와 같은 이유). `tasks_rep3`·`tasks_rep4`는 집에 있고, 같은 과제인지는 sha256으로 본다.
- 콘솔 로그(`results/console_*.log`)는 결과 폴더 밖이라 묶음에 들어가지 않는다. 문제가 있었으면 따로 가져간다.

집 Windows PowerShell에서 (새 폴더 `E:\memcliff-results\batch3`를 만들어 그 안에 묶음 셋과 서버의 Llama 3.2 과제 폴더를 받는다):
```powershell
PS> mkdir E:\memcliff-results\batch3 -Force
PS> cd E:\memcliff-results\batch3
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post3.tar.gz .
PS> scp cpsgpu:~/memory-cliff/memcliff_run_rep3.tar.gz .
PS> scp cpsgpu:~/memory-cliff/memcliff_run_rep4.tar.gz .
PS> scp -r cpsgpu:~/memory-cliff/tasks/llama32-3b-q4km .
PS> Get-FileHash memcliff_run_*.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. Llama 3.2 과제의 sha256은 만든 날짜에 따라 달라지므로, 분석할 때 집의 `tasks/llama32-3b-q4km`은 이 서버 사본(또는 서버에서 만든 날짜로 집에서 다시 만든 것)이어야 한다.

**묶음 풀기** (16단계처럼 집의 작업 폴더에서): 세 묶음은 `results/run_post3`, `results/run_rep3`, `results/run_rep4`로 푼다. 묶음 안의 `tasks/*/manifest.json`은 풀지 않는다(집의 과제를 그대로 쓴다). `/mnt/e/memcliff-results/batch3`는 위에서 받은 `E:\memcliff-results\batch3`다.
```bash
$ tar xzf /mnt/e/memcliff-results/batch3/memcliff_run_post3.tar.gz results/run_post3
$ tar xzf /mnt/e/memcliff-results/batch3/memcliff_run_rep3.tar.gz results/run_rep3
$ tar xzf /mnt/e/memcliff-results/batch3/memcliff_run_rep4.tar.gz results/run_rep4
```
집에서는 `python -m memcliff analyze-posthoc`로 비교한다.

---

## 16단계 (집): 확인 도우미 — `analyze-verify`, `export-demo`, `ask` (docs/verifier_plan.md)
서버가 아니라 **집에서** 한다. 판정 기준(확신도 0.79 이하, 세 단계, 미리 정한 판정)은 `docs/verifier_plan.md`에 사후 데이터를 보기 전에 고정했다. 명령은 run1을 분석한 집의 작업 폴더(`results/run1`, `tasks/`, `analysis/run1/`이 있는 곳)에서, 저장소의 Python 환경으로 실행한다.

1. **사후 데이터를 읽기 전에 이 커밋을 태그로 고정한다** (예: `git tag verifier-frozen`). 이 태그는 이미 `e3eacec`에 있고, 3차 사후 탐색(`run_post3`, `run_rep3`, `run_rep4`)은 확인 도우미의 시험 데이터가 아니다. 집 저장소에서, 묶음을 풀기 전에:
```bash
$ git log -1 --oneline
$ git tag verifier-frozen
```
2. **묶음 풀기**: 14단계의 묶음은 `results/run_post`, `results/run_rot`, `results/run_rep2`로 푼다. 묶음 안의 `tasks/*/manifest.json`은 풀지 않는다(집의 과제를 그대로 쓴다). `run_post`는 2차 묶음(`batch2` 폴더, 단계 10·11·15·16이 모두 들어 있다)을 푼다(2차를 하지 않았으면 1차 묶음). 아래 `/mnt/e/memcliff-results`는 묶음을 받은 폴더로 바꾼다.
```bash
$ tar xzf /mnt/e/memcliff-results/batch2/memcliff_run_post.tar.gz results/run_post
$ tar xzf /mnt/e/memcliff-results/memcliff_run_rot.tar.gz results/run_rot
$ tar xzf /mnt/e/memcliff-results/memcliff_run_rep2.tar.gz results/run_rep2
```
3. **`tasks_rep2` 확인**: 묶음에는 없다. 집에서 다시 만든 `tasks_rep2`를 쓰고, sha256 앞 16자리가 14단계 표의 값과 같은지 본다:
```bash
$ sha256sum tasks_rep2/gemma3-12b-q4km/S1.jsonl     # 6584267ac372b6b9로 시작해야 한다
```
4. **평가** (`analysis/verify/`에 `summary.json`, `metrics.csv`):
```bash
$ python -m memcliff analyze-verify
```
- 기본으로 `run_post`·`run_rot`(과제 `tasks`), `run_rep2`(과제 `tasks_rep2`)를 시험 데이터로, run1을 기준을 정한 데이터(참고)로 읽는다.
- 판정은 계획한 시험 데이터(`run_post` 단계 10·11·15·16, `run_rot` 단계 13·14, `run_rep2` 단계 12)가 모두 있을 때만 최종이다. `판정 (일부 run만 — 잠정)`이 보이면 빠진 run이나 단계가 있다(`summary.json`의 `verdicts`에 `"complete": false`, `missing`에 빠진 것, 예: `run_post/phase15`). 그 판정은 최종 결과로 쓰지 않는다. 종료 코드 1이면 읽다가 오류가 난 run이 있다.
5. **시연 페이지**: 저장소의 `demo/data.js`(run1만, 커밋된 것)는 그대로 두고, 페이지 폴더를 복사해 그 안에 만든다. `analysis/verify/summary.json`이 있으면 그 값을 경고 성적으로 쓴다.
```bash
$ cp -r ~/memory-cliff/demo demo_posthoc
$ python -m memcliff export-demo --run run1=tasks --run run_post=tasks --run run_rot=tasks --run run_rep2=tasks_rep2 --out demo_posthoc/data.js
```
- `demo_posthoc/index.html`을 브라우저로 연다(인터넷 없이 열린다). 10 MB를 넘으면 만들지 않고 종료 코드 2로 멈춘다.
6. **질문 하나 확인** (`ask`, 아무 때나): 모델과 압축을 주면 llama-server를 직접 띄우고 끝나면 끈다. 이미 떠 있는 서버는 `--url`로 쓴다(이 컴퓨터가 아닌 주소면 문서 전체가 그 주소로 간다는 알림이 나온다).
```bash
$ python -m memcliff ask --doc doc.txt --question "What is the access code for the old archive room?" --kind number --model-id llama31-8b-q4km --kv q4_0-q4_0
$ python -m memcliff ask --doc doc.txt --question "What is the access code for the old archive room?" --kind number --url http://127.0.0.1:8090 --split
```
- `--kind`: `number`(5~9자리 숫자), `hash`(8자리 이상 16진수), `ip`(IPv4), `text`(문장). 값을 뽑지 못한 답은 거절이 아니라 `값을 뽑지 못함`으로 나온다. `--split`은 문서를 30,720토큰 이하 조각으로 나눠 다시 묻고, `--json`은 결과를 JSON으로 낸다.

---

## 17단계: 4차 사후 탐색 (docs/posthoc_plan.md)
15단계(3차)가 모두 끝나고 묶음을 집으로 보낸 뒤, 집에서 "진행"을 받으면 **서버에서** 한다. S7h(S7과 같은 문서, 방해 바늘 7개와 목표 바늘의 값만 32자리 16진수 해시)를 Gemma 3 12B(C3)와 Llama 3.2 3B(C5)로, 양성 대조군 Qwen2.5-7B(C6)를 S2·S7, 2K~16K 네 길이로 두 창에서 동시에 돌린다. 결과는 새 `--run-id` 두 개에만 쓴다: 단계 21~23은 `run_post4`(회전 켬), 단계 24는 `run_rot4`(회전 끔).

| 단계 | 내용 | 시도 수 | 창 | run-id | 회전 |
| --- | --- | --- | --- | --- | --- |
| 21 | C3 Gemma 12B f16-f16 → q4_0-q4_0 × S7h | 400 | A | `run_post4` | 켬 |
| 22 | C5 Llama 3B f16-f16 → q4_0-q4_0 × S7h | 400 | B | `run_post4` | 켬 |
| 23 | C6 Qwen 7B f16-f16 → q4_0-q4_0 → q4_0-f16 → f16-q4_0 × S2·S7, 2K~16K | 800 | B | `run_post4` | 켬 |
| 24 | C6 Qwen 7B q4_0-q4_0 × S2·S7, 2K~16K | 200 | B | `run_rot4` | **끔** |

- 회전은 14단계와 같은 규칙이다. `run`은 단계 24를 `LLAMA_ATTN_ROT_DISABLE=1`일 때만, 단계 21~23은 변수가 없을 때(또는 `0`)만 시작한다. 맞지 않으면 그 단계를 시작하지 않고(요약 줄 `did not run: ...`) 다음 단계로 간다. 이 변수는 **창 B에서 단계 22·23이 끝난 뒤, 단계 24 동안만** 켠다.
- C6(Qwen)의 서버 최대 길이는 학습 문맥과 같은 32,768이다. 그래서 C6의 요약표는 `ctx 32768`이 맞다(C3·C5는 `131072`). 단계 23·24는 2048·4096·8192·16384 네 길이만 돈다.
- 모든 과제는 원래 `tasks/`에 있다 (`--tasks-dir`를 붙이지 않는다).
- 확인 도우미(16단계: `analyze-verify`, `ask`)는 4차 자료에 쓰지 않는다 (`docs/posthoc_plan.md` 4차 읽기 규칙 4: 시험 데이터는 1·2차로 고정). S7h는 확인 도우미가 다루는 과제도 아니다. 4차는 집에서 `analyze-posthoc`로만 본다.

**명령은 한 줄씩 붙여 넣는다** (여러 줄을 한꺼번에 붙여 넣으면 `git pull`이 토큰을 묻는 동안 뒤의 줄이 그 입력으로 먹힌다). 아래 상자 하나에 명령이 하나씩 있다. 한 상자를 붙여 넣고 끝난 것을 본 뒤 다음 상자로 간다.

**준비** (셸 설정 줄(1단계 끝)을 친 셸에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
```
```bash
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```
```bash
$ python -m pytest -q
```

**모델 받기** (약 4.7 GB, 2단계와 같은 `~/models`에. `check`보다 먼저: `check`는 이제 C6의 파일도 보고, 없으면 `model file missing: ...`로 멈춘다):
```bash
$ cd ~/models
```
```bash
$ curl -fL --retry 3 -O https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
```
```bash
$ ls -l ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
```
- 크기(바이트)가 정확히 4,683,074,240이어야 한다. 다르거나 받다가 끊겼으면 그 파일을 지우고 `curl` 줄을 다시 친다.
- 파일 이름은 `memcliff/config.py`의 `COMBOS`(C6)와 정확히 같아야 한다: `Qwen2.5-7B-Instruct-Q4_K_M.gguf`.
```bash
$ sha256sum ~/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
```
- 값이 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`이어야 한다 (`docs/plan.md`의 값, 약 30초). 다르면 멈추고 집으로 알린다.
- 모델 사용 조건(Qwen2.5-7B-Instruct: Apache 2.0)을 확인한다.
```bash
$ cd ~/memory-cliff
```

**환경 점검** (모델 여섯 개의 sha256을 계산하느라 몇 분 걸린다):
```bash
$ python -m memcliff check --gpus 0,1 --run-id run_post4
```
- 마지막 줄 `check OK`. `results/run_post4/env-<UTC 시각>.json`에 C6 파일의 sha256이 남는다. `model file missing: ...`이면 위 모델 받기를 다시 본다.

**과제 만들기** (두 창을 시작하기 전에, 원래 `tasks/`에):
- `manifest.json`은 그 자리에서 다시 쓰이므로, `gen-tasks`는 어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만 돌린다. `--scenarios` 없이 돌리지 않는다. Qwen 줄은 `--lengths`도 빠뜨리지 않는다(`--lengths`만 없으면 S2·S7을 8길이로 모두 만들고, `--scenarios`까지 없으면 S1·S2·S7을 8길이로 만든다. 단계 23·24는 2K~16K 네 길이만 쓴다).
- Gemma·Llama 줄은 `tasks/gemma3-12b-q4km/`, `tasks/llama32-3b-q4km/`에 `S7h.jsonl`만 더한다 (다른 과제 파일은 바이트 그대로, `manifest.json`에 한 항목이 더해진다). Qwen 줄은 새 모델 폴더 `tasks/qwen25-7b-q4km/`에 `S2.jsonl`, `S7.jsonl`을 네 길이로만 만든다(파일마다 100과제).
- 4차는 집에서 미리 만든 값이 없다. 줄마다 출력의 sha256 값을 적고(아래), `date` 출력 두 개와 함께 집으로 보낸 뒤 계속한다(멈추지 않는다). 집은 서버의 과제 폴더를 가져가 분석한다(맨 아래).
```bash
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S7h --gpus 0,1
```
- 출력 줄 `tasks/gemma3-12b-q4km/S7h.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 sha256 값을 적는다.
```bash
$ date
```
```bash
$ python -m memcliff gen-tasks --model-id llama32-3b-q4km --scenarios S7h --gpus 0,1
```
```bash
$ date
```
- 출력 줄 `tasks/llama32-3b-q4km/S7h.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 sha256 값과, 그 앞뒤 `date` 출력 두 개를 적는다. Llama 3.2의 채팅 틀이 프롬프트에 만든 날짜(`Today Date: ...`)를 넣으므로 이 값은 만든 날짜에 따라 달라진다 (3차와 같다).
```bash
$ python -m memcliff gen-tasks --model-id qwen25-7b-q4km --scenarios S2,S7 --lengths 2048,4096,8192,16384 --gpus 0,1
```
- `building S2: lengths 2048, 4096, 8192, 16384, ...`가 나오고, 출력 줄 `tasks/qwen25-7b-q4km/S2.jsonl: 100 tasks, sha256 <앞 16자리>, ...`와 `S7.jsonl`의 같은 줄, 두 sha256 값을 적는다.

**두 창 동시에** (tmux 창 둘, 창마다 셸 설정 줄부터). 두 창 모두 `echo`로 회전 변수가 없는지 먼저 본다. `rot=unset`이 아니면 `unset LLAMA_ATTN_ROT_DISABLE`를 치고 다시 본다.

**창 A** (Gemma 12B S7h, 단계 21, 약 6.5시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 21 --gpus 0,1 --port 8090 --run-id run_post4 2>&1 | tee -ai results/console_post4_A.log
```
- 확인은 9단계와 같다: 단계별 요약 줄이 `ok`, 요약표의 `status`가 모두 `ok`, `ctx`가 모두 `131072`, `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.

**창 B** (Llama 3B S7h, 그다음 Qwen 7B. 짧은 시험부터 단계 24까지 모두 약 4시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff dry-run --combo C6 --gpus 2,3 --port 8091 --run-id run_post4
```
- 짧은 시험(약 5분): C6의 f16-f16·q4_0-q4_0·q4_0-f16·f16-q4_0 × S2·S7 × 길이 2K·8K = 16회. 결과: `results/run_post4/dry_run_C6/`.
- 요약표: 모든 조건 `status ok`, `ctx 32768`, `fallback no`. 아니면 멈추고(단계 22~24를 돌리지 않는다) `results/run_post4/dry_run_C6/`을 묶어 집으로 보낸다. 창 A는 그대로 둔다.
- `--port 8091`: 창 A가 8090을 쓴다 (dry-run의 기본 포트도 8090).

dry-run이 모두 `ok`이면 같은 창에서 단계 22·23 (회전 켬):
```bash
$ python -m memcliff run --phases 22,23 --gpus 2,3 --port 8091 --run-id run_post4 2>&1 | tee -ai results/console_post4_B.log
```
- 확인은 9단계와 같다. 다만 `ctx`는 C5 `131072`, C6 `32768`이다. 그래서 9단계 2번의 상태 줄 확인(`grep -h -v '"ctx_used": 131072, ...'`)을 `run_post4`에 하면 C6(단계 23)의 줄이 모두 나온다. 그 줄이 `"status": "ok", "ctx_used": 32768, "oom_lengths": []`이면 맞다(단계 24의 `run_rot4`도 같다).

단계 22·23의 요약 줄이 모두 `ok`인 것을 본 뒤, **같은 창에서 회전을 끄고** 단계 24:
```bash
$ export LLAMA_ATTN_ROT_DISABLE=1
```
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=1 이어야 한다
```
```bash
$ python -m memcliff run --phases 24 --gpus 2,3 --port 8091 --run-id run_rot4 2>&1 | tee -ai results/console_rot4_B.log
```
- `--run-id run_rot4`: 단계 24만 새 결과 폴더에 쓴다. 이어서 할 때도 `export`와 `echo`부터 같은 창에서 한다.
- **단계 24는 반드시 `--run-id run_rot4`로 돌린다.** `run_post4`로 돌려도 `run`은 받아들이지만, 그러면 `analyze-posthoc`가 회전 끔 비교(`qwen_q4_rotoff_vs_f16`, `qwen_rotoff_vs_roton`)를 `not run`으로 낸다.

단계 24가 끝나면 같은 창에서 회전이 정말 꺼졌었는지 서버 로그로 확인한다:
```bash
$ grep -h "attention rotation force disabled" results/run_rot4/phase24/server_logs/*.log | head -2
```
- `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`가 든 줄이 나와야 한다 (14단계와 같은 줄).
- **아무것도 나오지 않으면 단계 24는 회전이 켜진 채 돌았다.** `run_rot4`를 그대로 묶되, 이 사실과 `echo` 줄의 출력을 집으로 알린다 (집에서 그 결과를 회전 끔으로 쓰지 않는다).

마지막으로 **같은 창에서 회전을 다시 켠다**:
```bash
$ unset LLAMA_ATTN_ROT_DISABLE
```
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```

**두 창이 모두 끝나면 묶어서 집으로** (어느 결과 폴더에도 `--tasks-dir`를 붙이지 않는다):
```bash
$ python -m memcliff bundle --run-id run_post4
```
```bash
$ python -m memcliff bundle --run-id run_rot4
```
- `memcliff_run_post4.tar.gz`, `memcliff_run_rot4.tar.gz`가 생기고 각각 `sha256 <값>`이 나온다.
- 콘솔 로그(`results/console_*.log`)는 결과 폴더 밖이라 묶음에 들어가지 않는다. 문제가 있었으면 따로 가져간다.

집 Windows PowerShell에서 (새 폴더 `E:\memcliff-results\batch4`를 만들어 그 안에 묶음 둘과 서버의 4차 과제 폴더 셋을 받는다):
```powershell
PS> mkdir E:\memcliff-results\batch4 -Force
```
```powershell
PS> cd E:\memcliff-results\batch4
```
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post4.tar.gz .
```
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run_rot4.tar.gz .
```
```powershell
PS> scp -r cpsgpu:~/memory-cliff/tasks/gemma3-12b-q4km .
```
```powershell
PS> scp -r cpsgpu:~/memory-cliff/tasks/llama32-3b-q4km .
```
```powershell
PS> scp -r cpsgpu:~/memory-cliff/tasks/qwen25-7b-q4km .
```
```powershell
PS> Get-FileHash memcliff_run_*.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. 집의 분석은 이 서버 사본 과제 폴더 셋을 쓴다. 그 과제 파일의 sha256은 결과 폴더마다 `job_meta.json`에 적힌 값과 같아야 한다 (`analyze-posthoc`가 맞대 보고, 다르면 그 결과 폴더(`run_post4`나 `run_rot4`)를 읽는 비교가 모두 `error`가 되고 종료 코드 1로 끝난다).

**묶음 풀기** (16단계처럼 집의 작업 폴더에서): 두 묶음은 `results/run_post4`, `results/run_rot4`로 푼다. 묶음 안의 `tasks/*/manifest.json`은 풀지 않는다(과제는 위의 서버 사본을 쓴다). `/mnt/e/memcliff-results/batch4`는 위에서 받은 `E:\memcliff-results\batch4`다.
```bash
$ tar xzf /mnt/e/memcliff-results/batch4/memcliff_run_post4.tar.gz results/run_post4
```
```bash
$ tar xzf /mnt/e/memcliff-results/batch4/memcliff_run_rot4.tar.gz results/run_rot4
```

**과제 폴더 넣기** (같은 작업 폴더에서. `analyze-posthoc`는 작업 폴더의 `tasks/`만 읽고 `--tasks-dir`가 없다): 1~3차 분석이 쓴 집의 `tasks/gemma3-12b-q4km`, `tasks/llama32-3b-q4km`을 `tasks_before_batch4/`로 옮겨 두고 그 과제 파일(`*.jsonl`)의 sha256을 적은 뒤, 서버 사본 셋을 `tasks/`에 복사하고, 전에 있던 과제 파일이 바이트 그대로인지 본다.
```bash
$ mkdir tasks_before_batch4
```
```bash
$ mv tasks/gemma3-12b-q4km tasks/llama32-3b-q4km tasks_before_batch4/
```
```bash
$ (cd tasks_before_batch4 && sha256sum */*.jsonl > sha256.txt)
```
```bash
$ cp -r /mnt/e/memcliff-results/batch4/gemma3-12b-q4km /mnt/e/memcliff-results/batch4/llama32-3b-q4km /mnt/e/memcliff-results/batch4/qwen25-7b-q4km tasks/
```
```bash
$ (cd tasks && sha256sum -c ../tasks_before_batch4/sha256.txt)
```
- 줄마다 `: OK`여야 한다 (Gemma 12B의 `S1`·`S2`·`S3`·`S7`, Llama 3.2의 `S1`·`S7`). 그러면 1~3차의 집 분석은 그대로이고, 서버 사본에서 더해진 것은 `S7h.jsonl`(과 `manifest.json`의 그 항목)과 Qwen 폴더뿐이다.
- `FAILED`가 한 줄이라도 나오면 백업에서 되돌리고(`rm -rf tasks/gemma3-12b-q4km tasks/llama32-3b-q4km tasks/qwen25-7b-q4km` 뒤 `mv tasks_before_batch4/gemma3-12b-q4km tasks_before_batch4/llama32-3b-q4km tasks/`) `analyze-posthoc`를 돌리지 않는다.

집에서는 `python -m memcliff analyze-posthoc`로 비교한다 (4차는 `summary.json`의 `batch4`, `comparisons_batch4.csv`, `success_by_length_batch4.csv`).

---

## 18단계: 5차 사후 탐색 (docs/posthoc_plan.md)
17단계(4차)의 두 창이 모두 끝나고 4차 묶음(`memcliff_run_post4.tar.gz`, `memcliff_run_rot4.tar.gz`)을 만든 뒤, 집에서 "진행"을 받으면 **서버에서** 한다. 실제 OpenSSH 로그 과제(S6)를 Gemma 3 12B(C3)로, 실제 Sysmon 로그 속 실제 프로세스 실행 기록의 SHA256을 묻는 과제(S8)를 Gemma 3 12B와 Llama 3.1 8B(C1)로 두 창에서 동시에 돌린다. 결과는 새 `--run-id` `run_post5`에만 쓴다 (모두 회전 켬).

| 단계 | 내용 | 시도 수 | 창 | run-id | 회전 |
| --- | --- | --- | --- | --- | --- |
| 25 | C3 Gemma 12B f16-f16 → q4_0-q4_0 × S6 | 400 | A | `run_post5` | 켬 |
| 27 | C1 Llama 8B f16-f16 → q4_0-q4_0 × S8 | 400 | A (단계 25 다음) | `run_post5` | 켬 |
| 26 | C3 Gemma 12B f16-f16 → q4_0-q4_0 × S8 | 400 | B | `run_post5` | 켬 |

- 회전은 14단계와 같은 규칙이다. `run`은 단계 25~27을 `LLAMA_ATTN_ROT_DISABLE`이 없을 때(또는 `0`)만 시작한다. 이 단계에서는 어느 창에서도 이 변수를 켜지 않는다.
- S8의 요청만 생성 상한이 160토큰이다(64자리 SHA256 답이 64토큰에 들어가지 않을 수 있어서). S6(단계 25)을 포함한 다른 과제는 64토큰 그대로다. 요청 기록(`answers_*.jsonl`)마다 쓴 상한이 `n_predict`로 남는다 (아래 확인).
- 모든 과제는 원래 `tasks/`에 있다 (`--tasks-dir`를 붙이지 않는다). 새 모델은 없다 (C1·C3 파일은 2단계에서 받았다).
- 확인 도우미(16단계: `analyze-verify`, `ask`)는 5차 자료에 쓰지 않는다 (`docs/posthoc_plan.md` 5차 읽기 규칙 4). 5차는 집에서 `analyze-posthoc`로만 본다.
- **S8 자료와 과제 파일은 GPL-3.0이다.** Sysmon 자료(`data/sysmon/evtx_data.csv`, EVTX-ATTACK-SAMPLES)와 그것으로 만든 과제 파일(`tasks/*/S8.jsonl`)은 저장소에 커밋하지 않고(`data/`와 `tasks/`는 git이 무시한다), 서버와 집의 과제 폴더를 저장소나 공개 페이지에 올리지 않는다. 집으로 가져가 분석하는 것은 된다.

**명령은 한 줄씩 붙여 넣는다** (여러 줄을 한꺼번에 붙여 넣으면 `git pull`이 토큰을 묻는 동안 뒤의 줄이 그 입력으로 먹힌다). 아래 상자 하나에 명령이 하나씩 있다. 한 상자를 붙여 넣고 끝난 것을 본 뒤 다음 상자로 간다.

**준비** (셸 설정 줄(1단계 끝)을 친 셸에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
```
```bash
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```
```bash
$ bash scripts/fetch_data.sh sysmon
```
- 약 4.3 MB를 받는다. 먼저 **NOTICE**가 나온다: 자료는 EVTX-ATTACK-SAMPLES의 `evtx_data.csv`이고 GPL-3.0이다 (위의 GPL-3.0 안내를 지킨다).
- 기대: `sysmon: .../data/sysmon/evtx_data.csv (4262506 bytes, sha256 9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff)`. 스크립트가 크기와 sha256을 고정값과 대조하고, 다르면 `error: sysmon: the download has ...`로 멈추며 아무것도 남기지 않는다. 그러면 멈추고 그 줄을 집으로 보낸다.
- 이미 받은 파일이 맞으면 `sysmon: .../data/sysmon/evtx_data.csv is already complete (4262506 bytes, sha256 9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff)`가 나온다. 이것도 통과다 (같은 크기와 sha256을 대조했다).
- 받기 자체가 안 되면(`curl: (6) Could not resolve host` 같은 `curl:` 줄로 끝남. 서버에서 `raw.githubusercontent.com`에 닿지 않는 경우) 집에서 확인한 사본을 보낸다. 서버에서 폴더를 만들고:
```bash
$ mkdir -p data/sysmon
```
- 집 PowerShell에서 (집 WSL의 사본을 `E:\memcliff-results\sysmon`에 복사한 뒤 그 폴더에서 보낸다. GPL-3.0 자료이므로 이 폴더도 공개하는 곳에 두지 않는다):
```powershell
PS> mkdir E:\memcliff-results\sysmon -Force
```
```powershell
PS> cd E:\memcliff-results\sysmon
```
```powershell
PS> Copy-Item \\wsl.localhost\Ubuntu\root\memory-cliff\data\sysmon\evtx_data.csv .
```
```powershell
PS> scp evtx_data.csv cpsgpu:~/memory-cliff/data/sysmon/
```
- 그다음 서버에서 위의 `bash scripts/fetch_data.sh sysmon`을 다시 친다. 이번에는 받지 않고 `... is already complete (4262506 bytes, sha256 9220b0725221244a6b61dff8dabbf382831c0fcc2ad9d261ae60cb1f2b082fff)`가 나와야 한다. `is not the pinned file`이 나오면(사본이 다름) 멈추고 그 출력을 집으로 보낸다.
```bash
$ ls -l data/logs/openssh.log
```
- 1차에 쓴 S6 로그다. `No such file or directory`이면 `bash scripts/fetch_data.sh logs`로 받은 뒤(2단계와 같다) 다음 줄로 간다.
```bash
$ sha256sum data/logs/openssh.log
```
- 값이 `89eee9e36c182722f9fadc6e5617a4818ffc66109e7e222b8f9e8b78fc3aa2f3`이어야 한다 (1차 준비 때 적은 값). 다르면 멈추고 집으로 알린다 (Gemma의 S6 과제를 만들지 않는다).
```bash
$ python -m pytest -q
```
- 실패(`failed`)가 없어야 한다. sysmon 자료를 받은 뒤라 S8 실제 자료 시험(`tests/test_sysmon.py`의 실제 파일 시험)도 건너뛰지 않고 돈다. 실패가 있으면 멈추고 출력 끝부분을 집으로 보낸다.

**환경 점검** (모델 여섯 개의 sha256을 계산하느라 몇 분 걸린다):
```bash
$ python -m memcliff check --gpus 0,1 --run-id run_post5
```
- 마지막 줄 `check OK`.

**과제 만들기** (두 창을 시작하기 전에, 원래 `tasks/`에):
- `manifest.json`은 그 자리에서 다시 쓰이므로, `gen-tasks`는 어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만 돌린다. `--scenarios` 없이 돌리지 않는다 (없으면 그 모델의 다른 과제까지 만들려 한다).
- Gemma 두 줄은 `tasks/gemma3-12b-q4km/`에 `S6.jsonl`, `S8.jsonl`을 하나씩, Llama 줄은 `tasks/llama31-8b-q4km/`에 `S8.jsonl`을 더한다 (8길이, 파일마다 200과제). 기존 과제 파일은 바이트 그대로이고, `manifest.json`에 항목만 더해진다.
- Gemma의 S6과 S8은 따로 만든다. `gen-tasks`는 한 명령의 과제를 모두 만든 뒤에야 `manifest.json`을 쓰므로, 한 명령으로 만들다 S8에서 멈추면 이미 만든 S6도 목록에 오르지 않아 단계 25까지 시작하지 못한다.
- S6은 `--logs`의 기본값 `data/logs/openssh.log`의 앞 20,000줄(`--log-lines` 기본값)로 만든다 (1차와 같은 생성기·줄 수). S8은 `--sysmon`의 기본값 `data/sysmon/evtx_data.csv`로 만든다.
- 5차는 집에서 미리 만든 값이 없다. 줄마다 출력의 sha256 값을 적고(아래), `date` 출력 두 개와 함께 집으로 보낸 뒤 계속한다(멈추지 않는다). 집은 서버의 과제 폴더를 가져가 분석한다(맨 아래).
- 어느 `gen-tasks` 줄이 `error:`로 끝나면 그 메시지를 집으로 보내고, 같은 줄을 무작정 다시 돌리지 않는다. 나머지 `gen-tasks` 줄은 그대로 돌리고, 과제 파일이 만들어진 단계만 시작한다. 창 A는 단계 25(Gemma S6)와 27(Llama 3.1 S8), 창 B는 단계 26(Gemma S8)이다. 예: Gemma S8만 실패했으면 창 A는 그대로 `--phases 25,27`로 돌리고 창 B는 시작하지 않고 집의 답을 기다린다. Llama S8이 실패했으면 창 A는 `--phases 25`로만 돌린다 (창 B는 그대로). Gemma S6이 실패했으면 창 A는 `--phases 27`로만 돌린다 (2026-11-24에 이렇게 되었다. 그 뒤는 아래 "Gemma S6 다시 만들기").
```bash
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S6 --gpus 0,1
```
- 출력 줄 `tasks/gemma3-12b-q4km/S6.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 sha256 값을 적는다. 2026-11-24 이후 코드에서는 1차 생성기로 길이를 못 맞춘 S6 과제를 끝 줄을 잘라 맞추고, 그런 과제가 있으면 다음 줄에 `S6: <수> of 200 tasks fitted by cutting an edge line: <과제 키>, ...`가 나온다. 그 줄도 적는다.
```bash
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S8 --gpus 0,1
```
- 출력 줄 `tasks/gemma3-12b-q4km/S8.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 sha256 값을 적는다.
```bash
$ date
```
```bash
$ python -m memcliff gen-tasks --model-id llama31-8b-q4km --scenarios S8 --gpus 0,1
```
```bash
$ date
```
- 출력 줄 `tasks/llama31-8b-q4km/S8.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 sha256 값과, 그 앞뒤 `date` 출력 두 개를 적는다. Llama 3.1의 채팅 틀도 프롬프트에 만든 날짜(`Today Date: ...`)를 넣으므로 이 값은 만든 날짜에 따라 달라진다 (17단계와 같은 주의, 15단계에서 Llama 3.1의 S7도 같았다).

**두 창 동시에** (tmux 창 둘, 창마다 셸 설정 줄부터). 두 창 모두 `echo`로 회전 변수가 없는지 먼저 본다. `rot=unset`이 아니면 `unset LLAMA_ATTN_ROT_DISABLE`를 치고 다시 본다.

**창 A** (Gemma 12B S6, 단계 25 → Llama 8B S8, 단계 27, 약 9.5시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 25,27 --gpus 0,1 --port 8090 --run-id run_post5 2>&1 | tee -ai results/console_post5_A.log
```
- 명령은 단계 25가 끝나면 바로 단계 27을 시작한다.

**창 B** (Gemma 12B S8, 단계 26, 약 6.5시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 26 --gpus 2,3 --port 8091 --run-id run_post5 2>&1 | tee -ai results/console_post5_B.log
```
- **10분쯤 뒤 S8 답 모양 확인** (짧은 문서부터 돌므로 이때 이미 기록이 있다). 창 B를 멈추지 않고 다른 셸에서(셸 설정 줄부터) 단계 26의 f16-f16 요청 기록 마지막 두 줄을 본다:
```bash
$ tail -n 2 results/run_post5/phase26/answers_C3_f16-f16.jsonl
```
- 줄마다 `"valid": true`, `"n_predict": 160`이 있고, `"output"`에 64자리 16진수 값이 들어 있어야 한다 (맞는 답인지는 여기서 보지 않는다). `"output"`이 비었거나, 중간에 잘렸거나, 16진수가 아니면 창 B를 멈추고(`Ctrl-C`) 이 두 줄을 집으로 보낸다. 파일이 아직 없으면 몇 분 뒤 다시 본다.
- 두 창 모두 확인은 9단계와 같다: 단계별 요약 줄이 `ok`, 요약표의 `status`가 모두 `ok`, `ctx`가 모두 `131072`(C1·C3), `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.
- 실제 로그 줄은 16진수가 많아 같은 토큰 수라도 시간이 더 걸릴 수 있다 (위 시간은 어림).

**두 창이 모두 끝나면** 한 창에서 상태 줄과 생성 상한을 확인한다. 상태 줄 (9단계 2번과 같다. 아무것도 나오지 않아야 한다):
```bash
$ grep -h -v '"ctx_used": 131072, "oom_lengths": \[\]' results/run_post5/phase*/status.jsonl
```
생성 상한 (요청 기록 파일마다, 그 파일에 적힌 `n_predict` 값별로 줄 수를 센다):
```bash
$ grep -o '"n_predict": [0-9]*' results/run_post5/phase2[5-7]/answers_*.jsonl | sort | uniq -c
```
- 여섯 줄이 나와야 한다 (단계마다 조건 둘). `phase26`·`phase27`(S8)의 줄은 모두 `"n_predict": 160`으로, `phase25`(S6)의 줄은 모두 `"n_predict": 64`로 끝나야 한다. 앞의 숫자는 기록 줄 수로 200 이상이다 (요청 실패를 다시 한 시도는 줄이 더 있다).
- 한 파일에 줄이 둘 이상 나오거나(값이 섞임), S8 파일에 160이 아닌 값이 있으면 멈추고 이 출력을 집으로 보낸다 (묶기는 그대로 한다).

**묶어서 집으로** (`--tasks-dir`를 붙이지 않는다):
```bash
$ python -m memcliff bundle --run-id run_post5
```
- `memcliff_run_post5.tar.gz`가 생기고 `sha256 <값>`이 나온다.
- 콘솔 로그(`results/console_*.log`)는 결과 폴더 밖이라 묶음에 들어가지 않는다. 문제가 있었으면 따로 가져간다.

집 Windows PowerShell에서 (새 폴더 `E:\memcliff-results\batch5`를 만들어 그 안에 묶음과 서버의 5차 과제 폴더 둘을 받는다. 이 폴더도 GPL-3.0 자료를 담으므로 공개하는 곳에 두지 않는다):
```powershell
PS> mkdir E:\memcliff-results\batch5 -Force
```
```powershell
PS> cd E:\memcliff-results\batch5
```
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post5.tar.gz .
```
```powershell
PS> scp -r cpsgpu:~/memory-cliff/tasks/gemma3-12b-q4km .
```
```powershell
PS> scp -r cpsgpu:~/memory-cliff/tasks/llama31-8b-q4km .
```
```powershell
PS> Get-FileHash memcliff_run_post5.tar.gz -Algorithm SHA256
```
서버에서 나온 sha256과 같은지 본다. 집의 분석은 이 서버 사본 과제 폴더 둘을 쓴다. 그 과제 파일의 sha256은 결과 폴더마다 `job_meta.json`에 적힌 값과 같아야 한다 (`analyze-posthoc`가 맞대 보고, 다르면 그 결과 폴더(`run_post5`)를 읽는 비교가 모두 `error`가 되고 종료 코드 1로 끝난다).

**묶음 풀기** (16단계처럼 집의 작업 폴더에서): 묶음은 `results/run_post5`로 푼다. 묶음 안의 `tasks/*/manifest.json`은 풀지 않는다(과제는 위의 서버 사본을 쓴다). `/mnt/e/memcliff-results/batch5`는 위에서 받은 `E:\memcliff-results\batch5`다.
```bash
$ tar xzf /mnt/e/memcliff-results/batch5/memcliff_run_post5.tar.gz results/run_post5
```

**과제 폴더 넣기** (같은 작업 폴더에서. `analyze-posthoc`는 작업 폴더의 `tasks/`만 읽고 `--tasks-dir`가 없다): 1~4차 분석이 쓴 집의 `tasks/gemma3-12b-q4km`, `tasks/llama31-8b-q4km`을 `tasks_before_batch5/`로 옮겨 두고 그 과제 파일(`*.jsonl`)의 sha256을 적은 뒤, 서버 사본 둘을 `tasks/`에 복사하고, 전에 있던 과제 파일이 바이트 그대로인지 본다.
```bash
$ mkdir tasks_before_batch5
```
```bash
$ mv tasks/gemma3-12b-q4km tasks/llama31-8b-q4km tasks_before_batch5/
```
```bash
$ (cd tasks_before_batch5 && sha256sum */*.jsonl > sha256.txt)
```
```bash
$ cp -r /mnt/e/memcliff-results/batch5/gemma3-12b-q4km /mnt/e/memcliff-results/batch5/llama31-8b-q4km tasks/
```
```bash
$ (cd tasks && sha256sum -c ../tasks_before_batch5/sha256.txt)
```
- 줄마다 `: OK`여야 한다 (집에 있던 두 모델의 과제 파일 모두). 그러면 1~4차와 1차(`run1`)의 집 분석은 그대로이고, 서버 사본에서 더해진 것은 Gemma 12B의 `S6.jsonl`·`S8.jsonl`, Llama 8B의 `S8.jsonl`(과 `manifest.json`의 그 항목)뿐이다.
- `FAILED`가 한 줄이라도 나오면 백업에서 되돌리고(`rm -rf tasks/gemma3-12b-q4km tasks/llama31-8b-q4km` 뒤 `mv tasks_before_batch5/gemma3-12b-q4km tasks_before_batch5/llama31-8b-q4km tasks/`) `analyze-posthoc`를 돌리지 않는다.

모두 `: OK`이면 집에서 비교한다:
```bash
$ python -m memcliff analyze-posthoc
```
- 5차는 `summary.json`의 `batch5`와 `comparisons_batch5.csv`, `success_by_length_batch5.csv`, `errors_by_length_batch5.csv`(S8 오답 종류, 길이별), `reference_by_length_batch5.csv`(나란히 놓을 합성 해시·S6 기준 곡선)이다. 오답 종류 표에 행이 없는 S8 쪽과 그 까닭은 `batch5`의 `errors_problems`에, 기준 쪽마다의 상태는 `batch5`의 `reference`에 있다.

---

## 19단계: 6차 사후 탐색 (K8V4)
18단계(5차)의 단계 25~27이 모두 끝나고 5차 묶음(`memcliff_run_post5.tar.gz`)을 만든 뒤, 집에서 "진행"을 받으면 **서버에서** 한다. Gemma 3 12B(C3)의 실제 로그 과제 둘(S8, S6)을 K만 8비트, V는 4비트로 둔 KV(K8V4, `q8_0-q4_0`)로 두 tmux 창에서 동시에 돌린다. 압축 없음(f16-f16)과 4비트(q4_0-q4_0)는 다시 돌리지 않고 5차 단계 25·26의 결과를 쓴다 (`docs/posthoc_plan.md` 6차). 결과는 새 `--run-id` `run_post6`에만 쓴다 (모두 회전 켬).

| 단계 | 내용 | 시도 수 | tmux 창 | run-id | 회전 |
| --- | --- | --- | --- | --- | --- |
| 29 | C3 Gemma 12B q8_0-q4_0 × S6 | 200 | 창 0 (쌍 A: GPU 0,1, 포트 8090) | `run_post6` | 켬 |
| 28 | C3 Gemma 12B q8_0-q4_0 × S8 | 200 | 창 1 (쌍 B: GPU 2,3, 포트 8091) | `run_post6` | 켬 |

- 각 단계는 비교 기준이 된 5차 단계와 **같은 GPU 쌍**에서 돌린다. 단계 25(S6)는 쌍 A, 단계 26(S8)은 쌍 B에서 돌았다. 창을 바꿔 치지 않는다.

- 회전은 14단계와 같은 규칙이다. `run`은 단계 28·29를 `LLAMA_ATTN_ROT_DISABLE`이 없을 때(또는 `0`)만 시작한다. 이 단계에서는 어느 창에서도 이 변수를 켜지 않는다.
- 생성 상한은 5차와 같다. S8(단계 28)은 160토큰, S6(단계 29)은 64토큰이다. 요청 기록(`answers_*.jsonl`)마다 쓴 상한이 `n_predict`로 남는다 (아래 확인).
- **과제 만들기(`gen-tasks`)는 하지 않는다.** 두 단계는 5차에 서버에서 만든 `tasks/gemma3-12b-q4km/S8.jsonl`과 `S6.jsonl`을 그대로 쓴다 (`--tasks-dir`를 붙이지 않는다). `run`이 과제 파일이 없다고 하거나(`error: tasks/gemma3-12b-q4km/S8.jsonl not found: ...`, 그 줄은 `gen-tasks`를 먼저 돌리라고 안내한다) sha256이 맞지 않는다고 하면, 안내와 달리 `gen-tasks`를 돌리지 않는다. 그 창은 그대로 두고 그 메시지를 집으로 보낸다.
- 확인 도우미(16단계: `analyze-verify`, `ask`)는 6차 자료에 쓰지 않는다 (`docs/posthoc_plan.md` 6차 읽기 규칙 5). 6차는 집에서 `analyze-posthoc`로만 본다.
- 묶음 안의 답 기록에는 GPL-3.0 자료(S8의 Sysmon 로그, 18단계)에서 나온 답이 들어 있다. 묶음과 그것을 받은 집 폴더를 저장소나 공개 페이지에 올리지 않는다.

**명령은 한 줄씩 붙여 넣는다** (여러 줄을 한꺼번에 붙여 넣으면 `git pull`이 토큰을 묻는 동안 뒤의 줄이 그 입력으로 먹힌다). 아래 상자 하나에 명령이 하나씩 있다. 한 상자를 붙여 넣고 끝난 것을 본 뒤 다음 상자로 간다. 서버 명령은 모두 tmux 창 안에서 친다. **tmux 창 0**은 쌍 A(GPU 0,1, 포트 8090), **tmux 창 1**은 쌍 B(GPU 2,3, 포트 8091)다. 두 창 모두 셸 설정 줄(1단계 끝)을 친 셸이어야 한다.

**준비** (tmux 창 0 안에서):
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
```
```bash
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```
```bash
$ python -m pytest -q
```
- 실패(`failed`)가 없어야 한다. 실패가 있으면 멈추고 출력 끝부분을 집으로 보낸다.
```bash
$ python -m memcliff check --gpus 0,1 --run-id run_post6
```
- 마지막 줄 `check OK`. (모델 여섯 개의 sha256을 계산하느라 몇 분 걸린다.)

**두 창 동시에**. 두 창 모두 `echo`로 회전 변수가 없는지 먼저 본다. `rot=unset`이 아니면 `unset LLAMA_ATTN_ROT_DISABLE`를 치고 다시 본다.

**tmux 창 0** (쌍 A: GPU 0,1, 포트 8090. Gemma 12B K8V4 × S6, 단계 29, 약 3.5시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 29 --gpus 0,1 --port 8090 --run-id run_post6 2>&1 | tee -ai results/console_post6_A.log
```

**tmux 창 1** (쌍 B: GPU 2,3, 포트 8091. Gemma 12B K8V4 × S8, 단계 28, 약 3.5시간):
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 28 --gpus 2,3 --port 8091 --run-id run_post6 2>&1 | tee -ai results/console_post6_B.log
```
- 단계마다 약 3.5시간 걸린다 (5차의 조건 하나가 약 3.1~3.3시간이었다). 두 창은 따로 끝난다.
- 두 창 모두 확인은 9단계와 같다: 단계 요약 줄이 `ok`, 요약표의 `status`가 `ok`, `ctx`가 `131072`, `K/V in log`가 `q8_0/q4_0`, `oom_lengths`가 `-`, `STOP: kv_mismatch` 없음. 멈추기·이어서 하기(같은 명령 다시)도 9단계와 같다.
- 명령이 끝나 프롬프트가 돌아왔는데 그 줄에 이상한 글자(터미널 제어 문자 찌꺼기)가 남아 있으면, 무엇을 치기 전에 `Ctrl+C`를 한 번 누른다. 그러면 빈 프롬프트가 된다.

**두 창이 모두 끝나면** tmux 창 0 안에서 상태 줄과 생성 상한을 확인한다. 상태 줄 (18단계와 같다. 아무것도 나오지 않아야 한다):
```bash
$ grep -h -v '"ctx_used": 131072, "oom_lengths": \[\]' results/run_post6/phase*/status.jsonl
```
생성 상한 (요청 기록 파일마다, 그 파일에 적힌 `n_predict` 값별로 줄 수를 센다):
```bash
$ grep -o '"n_predict": [0-9]*' results/run_post6/phase2[89]/answers_*.jsonl | sort | uniq -c
```
- 두 줄이 나와야 한다 (단계마다 조건 하나). `phase28`(S8)의 줄은 모두 `"n_predict": 160`으로, `phase29`(S6)의 줄은 모두 `"n_predict": 64`로 끝나야 한다. 앞의 숫자는 기록 줄 수로 200 이상이다 (요청 실패를 다시 한 시도는 줄이 더 있다).
- 줄이 둘보다 많거나(한 파일에 값이 섞임) 값이 다르면 멈추고 이 출력을 집으로 보낸다 (묶기는 그대로 한다).

**묶기** (tmux 창 0 안에서, `--tasks-dir`를 붙이지 않는다):
```bash
$ python -m memcliff bundle --run-id run_post6
```
- `memcliff_run_post6.tar.gz`가 생기고 `sha256 <값>`이 나온다. 그 값을 적어 집으로 보낸다.
- 서버 로그(`results/run_post6/phase28/server_logs/`, `results/run_post6/phase29/server_logs/`)도 묶음에 들어간다. 조건마다의 KV 버퍼 크기(6차 읽기 규칙 4)는 집에서 이 로그로 본다. 서버에서 따로 할 일은 없다.
- 콘솔 로그(`results/console_post6_*.log`)는 결과 폴더 밖이라 묶음에 들어가지 않는다. 문제가 있었으면 따로 가져간다.

집 Windows PowerShell에서 (새 폴더 `E:\memcliff-results\batch6`에 묶음 하나만 받는다. 과제 폴더는 5차 그대로이고 바뀌지 않았으므로 복사하지 않는다. 묶음은 GPL-3.0 자료에서 나온 답을 담으므로 이 폴더도 저장소나 공개하는 곳에 두지 않는다):
```powershell
PS> mkdir E:\memcliff-results\batch6 -Force
```
```powershell
PS> cd E:\memcliff-results\batch6
```
```powershell
PS> scp cpsgpu:~/memory-cliff/memcliff_run_post6.tar.gz .
```
- 받은 묶음의 sha256이 서버에서 적은 값과 같은지 본 뒤, 집에서 `results/run_post6`로 풀고 `analyze-posthoc`를 돌린다. 6차는 `summary.json`의 `batch6`과 `comparisons_batch6.csv`, `success_by_length_batch6.csv`, `errors_by_length_batch6.csv`(단계 28의 S8 오답 종류, 길이별. 5차 f16·4비트의 것은 `errors_by_length_batch5.csv`)이다. 집의 과제 폴더는 5차 때 넣은 서버 사본 그대로 쓴다.

---

## Gemma S6 다시 만들기 (5차, 2026-11-24)
코드 `0e6a063`에서 Gemma S6 `gen-tasks`가 `prompt for gemma3-12b-q4km|S6|65536|3|2 has 65519 tokens, outside 65536±16`로 멈췄다. 1차 생성기는 마지막 줄을 낱말 수로 어림해 자르는데, Gemma 토크나이저에서는 한 칸이 허용 범위를 1토큰 벗어났다. 그 뒤 코드는 **1차 생성기로 ±16 안에 드는 S6 과제는 그대로 두고, 안에 들지 못한 과제만** 끝 줄을 토큰 수를 세어 잘라 맞춘다 (`docs/posthoc_plan.md` 5차 "실험"의 실행 전 수정). 그래서 창 A는 단계 27만 먼저 돌렸고, 단계 25는 아래처럼 나중에 같은 창에서 돌린다.

**언제**: 창 A(tmux 창 0)의 단계 27이 끝난 뒤(요약 줄 `phase 27: ok`). 창 B(tmux 창 1)의 단계 26은 멈추지 않고 그대로 둔다.
- 단계 27이 끝나면 GPU 0·1과 포트 8090이 빈다. `gen-tasks`는 그 GPU에 모델을 올려 토크나이저로 쓴다. 단계 27이 도는 동안에는 하지 않는다.
- `gen-tasks`는 `tasks/gemma3-12b-q4km/manifest.json`을 다시 쓰지만, `run`은 단계마다 처음 조건을 시작할 때 한 번만 과제 목록과 커밋을 읽는다. 그래서 이미 돌고 있는 창 B(단계 26)의 과제와 기록 커밋은 바뀌지 않는다. `git pull`도 창 B에 영향이 없다.
- 위의 "어떤 `run`도 시작하거나 이어서 돌고 있지 않을 때만" 규칙은 그 단계가 시작하며 과제 목록을 읽는 순간 때문이다. 그래서 창 B가 멈춰 있으면 `gen-tasks`가 끝나기 전에는 창 B를 다시 시작(이어서 하기)하지 않는다.

**tmux 창 0 안에서** 한 줄씩:
```bash
$ git pull                              # Username과 Password(토큰)를 다시 묻는다
```
```bash
$ git log -1 --oneline                  # 집에서 알려 준 커밋
```
```bash
$ python -m pytest -q
```
- 실패(`failed`)가 없어야 한다 (서버 Python에서 새 코드 확인). 실패가 있으면 멈추고 출력 끝부분을 집으로 보낸다.
```bash
$ python -m memcliff gen-tasks --model-id gemma3-12b-q4km --scenarios S6 --gpus 0,1
```
- 출력 줄 `tasks/gemma3-12b-q4km/S6.jsonl: 200 tasks, sha256 <앞 16자리>, ...`의 값과, 그다음 줄 `S6: <수> of 200 tasks fitted by cutting an edge line: ...`가 나오면 그 줄 전체를 적어 집으로 보낸다. 그 줄이 없으면 잘라 맞춘 과제가 없는 것이다.
- `error:`로 끝나면 멈추고 그 메시지를 집으로 보낸다 (단계 25를 돌리지 않는다).
```bash
$ echo "rot=${LLAMA_ATTN_ROT_DISABLE:-unset}"     # rot=unset 이어야 한다
```
```bash
$ python -m memcliff run --phases 25 --gpus 0,1 --port 8090 --run-id run_post5 2>&1 | tee -ai results/console_post5_A.log
```
- 약 6.5시간. 확인은 9단계와 같다 (요약 줄 `ok`, `ctx` `131072`, `oom_lengths` `-`).
- 단계 25가 끝나고 창 B의 단계 26도 끝나면, 18단계의 "두 창이 모두 끝나면"부터 그대로 한다 (상태 줄, 생성 상한 여섯 줄, 묶기, 집으로).

---

## 중단된 뒤 이어서 하기
- **같은 명령을 다시 실행하면 된다** (새 창이면 셸 설정 줄부터). 이미 기록된 시도는 건너뛰고, 요청 실패로 기록된 시도는 다시 돌린다. 결과 파일 마지막 줄이 쓰다 만 상태(줄바꿈 없이 끝남)면 그 시도만 다시 한다.
- 더 할 것이 없는 조건은 `[C1 f16-f16] complete: ...`로 넘어간다. `run --phases`는 다 잰 단계를 `phase N: already complete (...); skipped`로 건너뛰고 멈춘 단계부터 잇는다.
- 이어서 실행하다 서버가 잠깐 안 켜져 `error` 줄이 붙어도 이미 모은 결과는 그대로 쓰인다. 같은 명령을 다시 실행하면 된다.
- `kv_mismatch`가 기록된 조건은 같은 결과 폴더에서 다시 실행되지 않는다 (9단계의 멈춤 규칙).
- `Ctrl-C`로 멈추면 서버도 함께 꺼진다 (`interrupted; run the same command again to resume`). 뒤에서 도는 실행은 `kill -INT <pid>`로 같게 멈춘다 (9단계).
- 터미널이 강제로 끊겨 llama-server가 남았는지 확인: `pgrep -u "$USER" -fa llama-server`. 남았으면 9단계처럼 그 쌍의 포트로만 끈다 (`pkill -u "$USER" -f "llama-server.*--port 8090"`, 쌍 B는 8091).
- 한 단계를 다른 쌍에서 이어 해도 된다 (GPU 2장, 같은 V100이면 허용; GPU 번호와 포트만 바꿈). 집과 상의한 뒤에만 한다.
- `status.jsonl`에는 실행할 때마다 줄이 붙는다 (지우거나 고치지 않는다). 결과 폴더의 `.lock`도 지우지 않는다.
- `... was started with a different ... use a new --run-id`: 그 결과 폴더를 시작한 뒤 과제·llama-server·빌드·모델·환경 변수·GPU 수나 종류 중 무엇이 바뀌었다. 이어서 실행하면 버전이 섞이므로 거부된 것이다. 서버에서 무엇을 바꿨는지(`git status`, `git log -1`) 확인하고 집에 물어본다. 되돌릴 수 없으면 집에서 알려 주는 새 `--run-id`로 실행한다.
- 저장소 커밋만 바뀌었으면(집의 지시로 `git pull`) 거부하지 않고 `warning: ... was started at commit ... and is resumed at commit ...` 한 줄 뒤 이어서 돈다 (8-3단계). 그 뒤의 기록에는 새 커밋(`repo_commit`)이 남는다.

## 문제 해결
메시지는 `error:`로 시작하는 줄에 나온다. 아래 인용은 코드의 문구 그대로다 (`...`은 경우마다 다른 부분).

**메모리 부족 (`status: "oom"`)**
- 이 서버(GPU 쌍)에서는 예상 밖이다. 그 조건은 llama-server가 131,072로 켜지지 않았거나(`detail`: `out of memory at ctx 131072: llama-server did not start. ...`) 처리 중에 메모리가 모자라 죽은 것이다(`llama-server ran out of memory during the run at ctx 131072; ...`). 더 작은 서버로는 아무것도 재지 않았고, 그때까지 131,072로 잰 시도는 그대로 남는다. 명령은 다음 조건·단계로 넘어가 끝까지 돈다 (종료 코드 1).
- `nvidia-smi`로 그 쌍의 GPU에 다른 사람의 프로세스가 있는지 본다. 남은 llama-server가 있으면 그 쌍의 포트로만 끈다 (`pkill -u "$USER" -f "llama-server.*--port 8090"`, 쌍 B는 8091).
- **명령이 끝나면 그 쌍은 다음 단계(10단계·12단계)로 가지 않고 집에 연락한다**: `bundle`로 묶어 보내고, 다른 프로세스가 보였는지 함께 적는다. 다른 쌍은 계속 돌려도 된다.
- 다른 사람의 프로세스가 원인이었고 그것이 끝났으면, 집의 답을 기다리는 동안 **같은 명령을 한 번 다시 실행해도 된다**. 기록된 시도는 건너뛰고 메모리 부족으로 못 잰 시도만 131,072로 다시 한다. 다시 `oom`이면 멈추고 집의 답을 기다린다.
- `--allow-reduced-ctx`(서버 최대 길이를 줄여서 재기)는 쓰지 않는다 (9단계).

**`kv_mismatch`**
- **본 실행(`run`, `rerun-subset`) 중이면 멈추는 지점이다.** `run --phases`는 목록의 남은 단계를 끝까지 돈 뒤 끝난다. 그 뒤 같은 명령을 다시 실행하지 않는다. `bundle`로 결과를 묶어 집으로 보낸다.
- `status.jsonl`의 `detail`과 `log`(서버 로그 경로)를 본다.
  - `requested K/V q4_0-f16, log shows K=f16 ...` 또는 `fallback warning ...`: 빌드에 그 K/V 조합이 빠졌거나 다른 빌드를 쓰고 있다. `check --gpus 0,1`을 다시 실행해 `GGML_CUDA_FA_QUANTS` 문제가 나오면 집과 상의한 뒤 `CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh --clean`으로 다시 빌드한다.
  - 대체 경고가 아닌 줄이 잘못 걸린 것 같으면 서버에서 고치지 말고 로그를 집으로 보낸다.
- 다시 재는 것은 빌드를 고친 뒤 **집에서 알려 주는 새 `--run-id`**로 **그 단계 전체**를 한다 (분석은 다시 잰 단계에 원래 단계의 시나리오가 다 있어야 받아들인다). 같은 과제를 쓰므로 5단계는 다시 하지 않는다.
- `dry-run`(6단계)에서 나온 경우는 6단계의 설명대로 다시 빌드하고 `dry_run` 폴더를 옮긴 뒤 다시 한다.

**GPU를 다른 사람이 쓰고 있음**
- `check`가 `other processes are using GPUs 0,1: python (pid ..., ... MiB). ...`로 실패한다. 다른 쌍의 GPU에 있는 프로세스는 세지 않는다. `nvidia-smi`로 확인하고 주인에게 문의하거나 끝날 때까지 기다린다.
- 어쩔 수 없을 때만 `check --allow-shared`. `run`은 멈추지 않고 조건마다 `shared_gpu: true`로 기록한다. 정확도는 그대로 쓰지만 속도·메모리, 그리고 메모리 부족 결과(`ctx_used`, `oom_lengths`)는 다른 프로세스 때문에 달라졌을 수 있어 따로 표시된다. `memory-curve`는 그 GPU를 혼자 쓸 때만 실행된다.

**빌드 실패**
- `error: nvcc (the CUDA compiler) was not found. ...`: 0단계의 nvcc 확인. 있는데 못 찾으면 `CUDACXX=/usr/local/cuda-12.4/bin/nvcc`를 빌드 줄 앞에 붙인다.
- `error: could not read the GPU compute capability; set CUDA_ARCHITECTURES (V100: 70)`: 빌드 줄 앞에 `CUDA_ARCHITECTURES=70`을 붙였는지 본다.
- `error: git not found. Activate the conda env first (scripts/setup_server_env.sh), from the repository:`: 셸 설정 줄을 치고 다시.
- `unsupported GNU version`: 시스템 gcc 8.5가 쓰였다. `--print-config`의 `CXX`가 `.venv`의 conda g++인지 본다 (3단계).
- `No space left on device`: `df -h ~` 확인, 정리 후 다시.
- 그 밖: 빌드 출력의 첫 `error` 줄을 집으로 보낸다. llama.cpp 태그는 바꾸지 않는다.

**환경·GPU 관련 메시지**
- 셸에 `CUDA_VISIBLE_DEVICES`가 남아 있음 (메모리 곡선이면 `--gpu selects the GPU`):
```text
error: CUDA_VISIBLE_DEVICES is set in this shell; unset it: --gpus selects the GPUs (`unset CUDA_VISIBLE_DEVICES`, then run the same command again)
```
  `unset CUDA_VISIBLE_DEVICES` 뒤 같은 명령을 다시 실행한다 (셸 설정 줄에 들어 있다). 새 셸마다 다시 생기면 `~/.bashrc` 등에서 설정되는 것이다. 선배·집에 문의한다.
- `--gpus`를 빠뜨림:
```text
error: several GPUs are visible: pass --gpus, e.g. --gpus 0,1 (nvidia-smi lists GPUs 0, 1, 2, 3); without it llama-server would spread over all of them
```
  명령에 `--gpus 0,1`(쌍 B는 `--gpus 2,3`)을 붙인다. 메모리 곡선은 `--gpu 2`, 한 장 재현성은 `--gpus 3` (10·11단계).
- 같은 결과 폴더를 다른 명령이 쓰는 중 (두 창의 목록에 같은 단계):
```text
error: another memcliff command is writing results/run1/phase1 (the same phase on both pairs?); nothing was started here
```
  그 단계는 아무것도 시작되지 않았고, `run --phases`는 목록의 다음 단계로 간다 (요약 줄 `did not run: ...`). 9단계의 쌍 배정을 지킨다. 다른 창이 그 단계를 끝낸 뒤 같은 명령을 다시 실행하면 그 단계는 `already complete`로 건너뛴다.
- 포트가 이미 쓰이는 중:
```text
error: port 8090 is in use (pair B uses --port 8091). If no other memcliff command uses it, a llama-server was left running: `pgrep -u $USER -fa llama-server` shows each one's --port; stop only the one on 8090 (`kill <pid>`)
```
  명령에 그 쌍의 포트를 붙였는지 먼저 본다 (쌍 A `--port 8090`, 쌍 B `--port 8091`). 맞는데도 나오면 `pgrep -u "$USER" -fa llama-server`로 그 포트의 서버만 찾아 `kill <pid>`.
  `pgrep`에 그 포트를 쓰는 내 llama-server가 없는데도 나오면 **다른 사용자**가 그 포트를 쓰는 것이다. 그 쌍의 포트를 아무도 쓰지 않는 다른 번호로 바꾼다 (예: 8094; `ss -ltn | grep ':8094 '`로 아무것도 나오지 않는 번호, 다른 쌍의 번호나 10·11단계의 8092·8093은 안 됨). 그 뒤 **그 쌍의 모든 명령**(placement-check, run, rerun-subset, memory-curve)에 바꾼 번호를 똑같이 붙이고, 바꾼 번호를 메모해 집으로 보낸다. 결과에는 영향이 없고, 이어서 실행할 때도 포트는 비교하지 않는다.
- 잠금이 안 되는 파일 시스템 (1단계의 `df -T`가 `nfs` 등):
```text
warning: could not lock results/run1/phase1/.lock ([Errno 37] No locks available): this file system does not support flock; going on without the lock, so make sure no other command writes this folder (never the same phase on both pairs)
```
  명령은 잠금 없이 그대로 돈다. 그 대신 두 창의 목록에 같은 단계가 있으면 막아 주지 못하므로 9단계의 쌍 배정을 반드시 지킨다. 이 줄이 나왔다고 집에 알린다.
- `error: git is not on PATH: activate the conda env first (conda activate "$PWD/.venv")` (`check`): 셸 설정 줄을 치고 다시.
- `GGML_CUDA_ENABLE_UNIFIED_MEMORY=... is set`: `unset GGML_CUDA_ENABLE_UNIFIED_MEMORY` 뒤 같은 명령을 다시 실행한다. 셸 설정 파일(`~/.bashrc` 등)에 들어 있으면 선배·집에 문의한다.
- `the llama.cpp build is a CUDA build (GGML_CUDA=ON) but nvidia-smi ...`: `nvidia-smi`가 PATH에 있어야 한다 (선배에게 문의).
- `the CUDA build has GGML_CUDA_FA=OFF ...`: `CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh --clean`으로 다시 빌드한다.
- `... was started with a different env_vars ...`: 그 결과 폴더를 시작할 때와 환경 변수가 다르다 (흔한 경우: 셸 설정 줄을 치지 않은 창). 메시지의 두 값을 보고 같게 맞춘 뒤 다시 실행한다. 모르겠으면 집에 물어본다.
- `status: "error"`, `detail: "n_ctx mismatch ..."`: llama-server가 요청한 서버 최대 길이보다 짧은 슬롯으로 켜졌다. 서버 로그(`log`)에 `the slot context (...) exceeds the training context of the model (...) - capping`이 있으면 학습 길이가 짧은 다른 모델 파일을 쓰고 있다는 뜻이다. 모델 파일 이름(2단계)을 확인하고 로그를 집으로 보낸다.
- llama-server가 켜지지 않고 서버 로그에 `error while loading shared libraries`나 `GLIBCXX`가 보이면: 로그를 집으로 보낸다.

**그 밖의 오류**
- `<명령> stopped: ...` 또는 `cannot read <파일> ...`: 메시지가 가리키는 파일(쓰다 끊긴 JSON, 지워졌거나 읽을 수 없는 파일 등)을 확인한다. 결과 파일은 손으로 고치지 않는다. 원인이 분명하지 않으면 메시지 전체와 그 파일을 집으로 보낸다.
- `status: "error"`: `detail`과 `log`의 서버 로그 끝부분을 본다. 같은 명령을 다시 실행하면 남은 시도를 잇는다. 되풀이되면 로그를 집으로 보낸다.
- `tasks/... not found` 또는 `... tasks this command needs are not in ...`: 5단계를 (그 모델에 대해) 다시 한다.
- `task files of <모델> were built by an older generator (version N); rebuild: gen-tasks --force ...`: 과제가 이 코드보다 오래된 생성기로 만들어졌다. 9단계를 시작하기 전이면 5단계를 그 모델에 대해 `--force`로 다시 한다. 이미 시작했다면 다시 만들지 말고 집에 묻는다.
- `docs/preregistration.md is not committed, or differs from the committed version: ...`: 먼저 `which git`으로 셸 설정 줄을 쳤는지 본다 (git이 없어도 이 메시지가 나온다). 쳤는데도 나오면 서버에서 이 파일을 고쳤거나 저장소가 덜 받아졌다. `git status`로 확인하고 `git checkout -- docs/preregistration.md`로 되돌린 뒤 `git pull`.
- `check`가 `llama.cpp source ... is at ..., expected b12342`: `CUDA_ARCHITECTURES=70 bash scripts/build_llamacpp.sh`로 다시 빌드한다.
