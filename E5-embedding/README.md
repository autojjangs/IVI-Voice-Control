# E5 임베딩 + 규칙 기반 차량 명령 실험

최종 평가는 [**eval_text_v3.json**](./eval_text_v3.json)의 한국어 발화 100개를 사용합니다. `benchmark_v2.py`와 `summarize_v2.py`를 실행할 때 모두 `--dataset v3`를 지정하세요.

| 파일 | 역할 |
|---|---|
| [`embedding_search.py`](./embedding_search.py) | E5-small로 한국어 명령과 차량 기능 설명을 벡터로 변환하고, 유사도가 높은 기능을 찾습니다. |
| [`rule_planner.py`](./rule_planner.py) | 복합 명령을 나누고 기기명, 음량, 온도 등을 추출해 실행 계획을 만듭니다. |
| [`benchmark_v2.py`](./benchmark_v2.py) | E5-small + 규칙과 GPT-6.2 Sol의 응답 시간을 측정하고, 실행 후 차량 상태를 정답과 비교합니다. |
| [`summarize_v2.py`](./summarize_v2.py) | 두 방식의 실행 기록을 읽어 정확도와 응답 시간을 마크다운 보고서로 정리합니다. |
| [`test_rule_planner.py`](./test_rule_planner.py) | 음량 조절, 기기 선택, 복합 명령 등의 처리 규칙을 테스트합니다. |
| [`eval_text_v3.json`](./eval_text_v3.json) | 블루투스, 음량·공조, 후석 취침, 복합 명령을 각 25문항씩 담고 있으며, 문항별 초기 조건과 정답을 제공합니다. |
| [`eval_text_v2.json`](./eval_text_v2.json) | 보고서에서 기존 20문항과 새로 추가한 80문항의 결과를 구분할 때 참조합니다. |
| [`server.py`](./server.py) | 가상 차량에서 실행 계획을 검증하고 명령에 따라 차량 상태를 변경합니다. |
| [`index.html`](./index.html) | 가상 차량의 조작 화면과 명령 처리 결과를 표시합니다. |
| [`capabilities.json`](./capabilities.json), [`capabilities_expanded.json`](./capabilities_expanded.json) | 기본 모드와 확장 모드의 차량 기능과 입력값 범위를 정의합니다. |
| [`initial_state.json`](./initial_state.json), [`initial_state_expanded.json`](./initial_state_expanded.json) | 기본 모드와 확장 모드의 차량 초기 상태를 정의합니다. |
| [`setup_embedding.ps1`](./setup_embedding.ps1) | Windows에서 E5-small 모델과 실행에 필요한 패키지를 설치합니다. |
| [`start_windows.bat`](./start_windows.bat) | Windows에서 확장 모드로 가상 차량 서버를 실행하고 브라우저를 엽니다. |
