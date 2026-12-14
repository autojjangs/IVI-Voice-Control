# M3 · Qwen 단독 추론

A는 [CUDA 12.8 실행기](../DriveScript_Qwen_T4_CUDA128.ipynb)의 기존 20개 응답이다. [프롬프트 실험](DriveScript_M3_Prompt_Test_T4.ipynb)은 A를 불러와 B와 C를 새로 측정한다. 실행 결과를 볼 때는 별도로 추론할 필요가 없다.

| 실험 | 지침 | 첫 시도 성공 | 재질문 | 출력 형식 오류 |
|---|---|---:|---:|---:|
| A | 기본 | 0/20 | 20 | 0 |
| B | 실행 지침과 예시 | 7/20 | 2 | 1 |
| C | B와 동일한 지침, 축소한 차량 상태 | 8/20 | 0 | 0 |

[분석 HTML](DriveScript_M3_v2_Analysis.html)은 내려받아 브라우저에서 연다. [결과 폴더](results/)에 원래 A와 A·B·C 비교 묶음이 있다. 두 파일의 A 기록은 동일하다. 전체 비교는 [문항별 CSV](../../../results/pilot20.csv)를 사용한다.
