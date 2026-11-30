# memory-cliff

기억 절벽 (Memory Cliff): llama.cpp에서 KV 캐시 압축 조건을 바꿔 가며 긴 문서 속 문장·숫자·해시 찾기 성공률, 메모리, 속도를 재는 측정 프로젝트.

- 설계: `docs/design.md`
- 구현 계획: `docs/plan.md`
- 개발 방식: 구현 계획과 코드는 AI 코딩 도구(Claude Code)와 함께 작성했습니다. 연구실 서버에서는 AI 에이전트 없이 `docs/runbook.md`의 스크립트를 직접 실행했습니다.
