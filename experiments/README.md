> 초기 구현을 보존한 문서다. 최종 Qwen 비교와 저장 결과는 [최상위 안내](../README.md)를 따른다.

# DriveScript 실험 M1–M5

각 조건 폴더에 실행 파일, 조건별 코드, 설명서와 결과 폴더가 있다. 이 `experiments` 폴더는 [IVI-Voice-Control](https://github.com/autojjangs/IVI-Voice-Control) 저장소 최상위에서 기존 [E5-embedding](../E5-embedding/) 폴더와 나란히 둔다. 두 폴더 사이에 압축 파일 이름으로 된 폴더를 하나 더 넣으면 실행 경로가 맞지 않는다.

| 조건 | 사용자 명령 처리 | EXAONE 호출 | 준비물 |
| --- | --- | --- | --- |
| [M1_TFIDF](M1_TFIDF/) | 문자 TF-IDF 검색과 공통 규칙 | 없음 | Python |
| [M2_E5_Rules](M2_E5_Rules/) | E5 검색과 공통 규칙 | 없음 | E5 |
| [M3_SLM](M3_SLM/) | 7개 기능 전체를 EXAONE에 전달 | 매번 | EXAONE |
| [M4_E5_SLM](M4_E5_SLM/) | E5가 추린 후보를 EXAONE에 전달 | 매번 | E5와 EXAONE |
| [M5_Selective_Hybrid](M5_Selective_Hybrid/) | 규칙으로 처리하거나 M4와 같은 방식으로 후보를 전달 | 선택적 | E5와 EXAONE |

M1과 M2는 검색 방식의 차이, M3와 M4는 후보 축소의 효과, M4와 M5는 선택 호출의 효과를 비교한다. M1과 M2는 같은 규칙으로 인자를 추출한다. M4와 M5는 같은 조건에서 절마다 상위 5개 기능을 검색하고 합집합을 만든다. M5의 규칙이 재질문하거나 실행 계획이 차단되면 EXAONE으로 넘긴다. 복합 명령이나 여러 기기명, 부정·보존 표현은 규칙 실행 전부터 EXAONE으로 넘긴다.

## 시작하기

1. Windows에서 Python 3.11을 권장한다. M1은 EXAONE이나 E5 없이 바로 실행할 수 있다. scikit-learn이 없는 환경에서는 표준 라이브러리로 TF-IDF를 계산한다. `--tfidf-backend sklearn`으로 구현을 고정할 수도 있다.
2. M2, M4, M5는 저장소의 [setup_embedding.ps1](../E5-embedding/setup_embedding.ps1)로 E5를 준비한다. 기존 E5 설치가 있으면 재사용한다. 기준 코드는 ONNX 연산 스레드를 2개로 고정했다. 이전 E5 응답 시간과 비교할 때는 같은 PC에서 M2를 다시 측정한다.
3. M3, M4, M5는 llama.cpp가 필요하다. Windows에서는 `winget install llama.cpp`로 설치하고 새 터미널을 연다. 이 폴더의 [start_exaone.cmd](start_exaone.cmd)를 실행하고 서버 창을 켜 둔다. 첫 실행은 [공식 EXAONE 4.0 1.2B Q4_K_M](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF)를 받는다. 로컬 8091 포트에서 CPU 2스레드로 동작한다.
4. 원하는 조건 폴더의 `run.cmd`를 더블클릭하면 별도 예문 4개로 시작한다. 여러 조건을 비교하려면 `experiments` 폴더에서 PowerShell을 열고 아래 명령 중 하나를 선택한다.

```powershell
# EXAONE 단독과 선택적 Hybrid만 확인
.\run.cmd M3 M5 --suite smoke

# 20문항 파일럿
.\run.cmd all --suite v2 --repeats 1

# 100문항을 5회씩 평가
.\run.cmd all --suite v3 --repeats 5

# 별도 실험으로 절마다 상위 3개만 EXAONE에 전달
.\run.cmd M4 M5 --suite v3 --repeats 1 --k 3 --tag top3
```

Python에서도 `python run.py M3 M5 --suite smoke`처럼 실행한다. 원래 v2의 20문항은 v3에 포함되므로 두 결과를 합산하지 않는다. 평가 조건을 바꾸면 `--tag`에 새 이름을 지정한다. 같은 명령은 기존 원본 기록에서 완료한 문항을 건너뛴다. 기존 다운로드 버전의 결과는 자동으로 이동하거나 섞지 않는다.

## 실행 결과와 GitHub

예를 들어 M5를 v3로 5회 실행하면 `M5_Selective_Hybrid/results/v3_5x_base/`에 저장된다. 기본 태그는 base다. 같은 조건과 태그를 사용해 각각 실행한 결과도 `comparison/v3_5x_base/`에서 자동으로 합쳐진다. 비교표에는 완료한 방법만 나온다. `python run.py --compare-only --suite v3 --repeats 5`로 저장된 요약표를 다시 합칠 수 있다.

| 파일 | 내용 | 기본 Git 정책 |
| --- | --- | --- |
| summary.csv | 첫 회 정확도, 상태 불일치, 재질문, 차단, 전체 성공 수, 시간 중앙값·평균·P95, SLM 호출률 | v3만 추적 가능 |
| by_task.csv | 과제별 지표 | v3만 추적 가능 |
| config.json | 데이터·코드 해시, 모델과 설정, 환경 정보 | v3만 추적 가능 |
| cases.json | 호출별 후보, 경로, 원문, 동작과 상태 변화. 이어서 실행할 때 사용 | 로컬 보관 |

최종본은 [루트 제외 목록](../.gitignore)에 따라 가중치와 임시 파일을 제외하고 검토한 원자료를 포함한다. 중단 사례는 results/diagnostics에 분리했다. 결과가 없는 폴더도 Git에 남도록 .gitkeep을 넣었다. 다른 PC에서 이미 공개한 요약만 받았다면 새 태그로 실행한다.

[공통 코드](common/core.py)는 기존 가상 차량, 7개 허용 기능, [채점기](../E5-embedding/benchmark_v2.py)를 사용한다. 시간은 입력 준비부터 실행 전 검증까지 측정한다. 예열과 채점은 제외하며 정확도는 첫 회, 시간 통계는 실패와 재질문을 포함한 전체 호출 기준이다. M3~M5의 토큰 수는 실제 모델 호출 건만 평균 낸다. [test_layout.py](test_layout.py)는 저장 경로와 재개 동작을 가상의 E5·EXAONE 응답으로 확인한다. 테스트 데이터는 임시 경로에만 기록한다.
