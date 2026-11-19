# 사후 탐색 계획

## 목적과 지위

등록된 실험(run1, 단계 1~9)의 결과를 본 뒤에 추가한 **탐색 실험**이다. 등록된 실험의 결과·검정·결론은 그대로 두며, 여기의 결과로 바꾸지 않는다. 이 문서를 커밋한 뒤에만 아래 실험을 돌리고, 아래 비교 목록에 있는 비교만 보고한다. 결과는 모두 새 `--run-id`에 쓰고 run1에는 쓰지 않는다(`memcliff run`이 사후 단계를 run1로 돌리면 거부한다).

## 실험

| 번호 | 내용 | 단계 | run-id |
| --- | --- | --- | --- |
| 1 | Gemma(C3) 8비트 KV(q8_0-q8_0) × S1 | 10 | `run_post` |
| 2 | Gemma(C3) K만 4비트(q4_0-f16)·V만 4비트(f16-q4_0) × S1 | 11 | `run_post` |
| 3 | 회전 끈 4비트(q4_0-q4_0): Llama(C1) × S1·S2·S3·S3c (단계 13), Gemma(C3) × S1 (단계 14). `LLAMA_ATTN_ROT_DISABLE=1`로 돌린다 | 13, 14 | `run_rot` |
| 4 | Gemma(C3) S1 재확인 (f16-f16, q4_0-q4_0), 새 과제 `tasks_rep2` (seed 20261209, doc_shift 1) | 12 | `run_rep2` |
| 5 | S7 다중 키: Llama(C1)·Gemma(C3) × f16-f16·q4_0-q4_0 (다음 묶음, Task 27) | 15, 16 | `run_post` |

`memcliff run`은 단계 13·14를 `LLAMA_ATTN_ROT_DISABLE=1`일 때만, 그 밖의 모든 단계(등록 단계 포함)는 그 변수가 없거나 `0`일 때만 시작한다.

## 회전과 f16

llama.cpp b12342는 하다마드 회전을 양자화 KV에만 적용한다(소스 `src/llama-kv-cache.cpp`; 서버 로그의 `init_rotation` 줄이 f16-f16에는 없다). 그래서 f16-f16은 회전을 꺼도 달라질 것이 없고, 회전 끈 조건은 run1의 f16-f16과 짝짓는다. 확인: `run_rot`에서 C1 dry-run을 돌려 f16-f16 출력이 run1 dry-run과 같은지 집에서 본다.

## 재확인

같은 과제로 다시 돌리면 출력이 같다(재현성 검사 120/120). 그래서 바늘(seed)과 문서 시작점(doc_shift)을 바꾼 새 과제 `tasks_rep2`로 돈다. 재확인 결과는 원래 결과(run1 단계 9)와 합치지 않고 나란히 보고한다.

## S7 정의

- S2와 같은 문장 틀의 바늘(키와 7자리 숫자) 1개를 그 칸의 깊이에 넣는다.
- 키와 숫자가 다른, 같은 틀의 방해 바늘 7개를 문서의 다른 위치에 넣는다. 8개는 서로 겹치지 않게 문서 전체에 흩어 놓는다(자세한 위치 규칙은 Task 27).
- 질문은 목표 키의 숫자다.
- 채점은 S2와 같다. 방해 바늘의 숫자를 답하면 `matched_distractor`로 따로 센다.
- 길이 8 × 위치 5 × 반복 5.

## 비교 목록

아래 ID는 Task 26의 `POSTHOC_COMPARISONS`에 그대로 쓴다.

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

## 검정

- 등록 실험과 같은 방법: 칸 25개 정확 부호 뒤집기 검정, 칸 부트스트랩 95% 구간.
- 주 9개는 Holm 보정(α 0.05) 결과를 적고, 보정 전 p도 함께 적는다.
- Holm은 늘 주 9개 전체로 계산하며, 상태가 ok가 아닌 주 비교는 p = 1로 넣고, 그런 비교나 짝 수가 설계보다 적은 주 비교가 있으면 결과를 "중간"(`interim`)으로 표시한다.
- 보조 2개는 보정 없이 기술만 한다.
- 모든 결과는 "사후 탐색"으로 보고한다.

## 읽기 규칙 (미리 정함)

1. 재확인(`gemma_q4_vs_f16_S1_rep2`)이 같은 방향(q4 < f16)을 보이지 않으면, Gemma 결과는 "한 번 관찰, 재현 안 됨"으로 보고한다.
2. 회전 끈 4비트가 나빠도 실무 권고(현재 빌드의 4비트 KV)는 바꾸지 않는다. 현재 llama.cpp는 회전이 기본이다.
3. S7은 모델별 비교 하나씩만 보고하고, 하위 분석을 덧붙이지 않는다.

## 서버 일정

1. 1차: 단계 10~14 (두 쌍)
2. 2차: 단계 15·16 (Task 27 뒤)
