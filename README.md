# DriveScript | 한국어 차량 음성 명령의 해석과 실행

“뒷자리에 아이가 자고 있으니 앞에서만 들리게 해 줘.” 운전자가 후석 취침 모드라는 이름을 몰라도 원하는 기능을 실행할 수 있을까? 차량 인포테인먼트(IVI) 시뮬레이터에서 텍스트 명령을 기능과 인수로 변환한 뒤, 실행 후 상태 전체를 정답과 비교했다.

[최종 보고서](docs/Report.md) · [실험 기록과 한계](docs/Experiment_log.md) · [실험 기록과 한계](docs/Experiment_log.md) · [기존 E5와 API 비교](Embedding_test.md) · [100개 기준 기록](results/reference100.csv) · [파일럿 20개](results/pilot20.csv) · [추가 80개](results/new80.csv) · [노트북 CPU](experiments/colab/m5_v2/ryzen_results/CPU.md)

## 핵심 결과

기본 데이터는 100개다. 파일럿 20개로 프롬프트와 분기를 조정한 뒤 나머지 80개에서 비교했다. 네 유형은 블루투스, 음량·공조, 후석 취침, 복합 명령이다. 유형마다 5개와 20개로 나뉜다. 첫 회 성공은 추가 대화 없이 한 번에 목표 상태를 만족한 경우다.

| 환경 | 방식 | 성공 | 상태 불일치 | 재질문 | 차단 | Qwen 호출 | 판단 중앙값 |
|---|---|---:|---:|---:|---:|---:|---:|
| Colab T4 | M1 문자 TF-IDF + 규칙 | 28/80 | 4 | 48 | 0 | 0 | 0.32 ms |
| Colab T4 | M2 E5 + 규칙 | 29/80 | 4 | 47 | 0 | 0 | 3.77 ms |
| Colab T4 | M5 복합·부정 등 선택 호출 | 38/80 | 34 | 1 | 7 | 62 | 630.29 ms |
| Colab T4 | M5-v2 재질문 때만 호출 | 48/80 | 27 | 1 | 4 | 47 | 548.79 ms |
| Colab CPU | M1 | 28/80 | 4 | 48 | 0 | 0 | 0.45 ms |
| Colab CPU | M2 | 29/80 | 4 | 47 | 0 | 0 | 17.29 ms |
| Colab CPU | M5-v2 | 49/80 | 26 | 1 | 4 | 47 | 41,889.54 ms |

M1과 규칙 처리는 T4 런타임에서도 CPU를 쓴다. Qwen은 Qwen2.5-1.5B-Instruct Q4_K_M이다. T4에서 M5-v2는 M2의 재질문 47건 중 19건을 해결했으나 23건은 실행 후 상태가 달랐다. 기존 gpt-6.2-sol API는 같은 80개에서 80개를 맞혔다. 서로 다른 실행 환경의 속도는 직접 순위화하지 않았다. M3 단독과 M4 상시 호출은 파일럿 기록만 있다.

## 결과를 먼저 검증하기

Python 3.10 이상에서 압축을 푼 저장소 루트로 이동한다. 아래 명령은 모델, API 키, GPU 없이 저장된 기록만 읽는다. 두 번째 명령은 각 입력에서 계획과 판정을 다시 계산한다. 마지막 명령은 노트북 비교표를 별도 폴더에 쓴다.

```powershell
python scripts/verify_results.py
Set-Location experiments/colab/m5_v2
python verify_m5_v2.py results/DriveScript_QwenC_3b6ed4a291_v2_1x_k5_cuda_cuda_trial1.zip results/DriveScript_QwenC_3b6ed4a291_new80_1x_k5_cuda_cuda_trial1.zip results/DriveScript_QwenC_3b6ed4a291_new80_1x_k5_cpu_cpu_trial1.zip
python compare_ryzen.py --out verified
```

문항별 CSV 세 개를 원자료에서 다시 쓰려면 루트에서 `python scripts/verify_results.py --write`를 사용한다. 원본 결과와 해시는 각 실험의 `results/`에 있다.

## 코드와 결과 위치

| 경로 | 내용 |
|---|---|
| [E5-embedding](E5-embedding/) | 시뮬레이터, 7개 기능, 초기 상태, v2·v3 발화, 검색·규칙, GPT 비교 코드 |
| [experiments](experiments/) | Windows M1~M5 초기 구현, 공통 저장 모듈과 오프라인 테스트. 초기 M3~M5는 EXAONE을 사용한다. |
| [M1 Windows](experiments/M1_TFIDF/results/v3_5x_base/) | 실제 100개 × 5회 원자료, 중단 후 저장 형식을 바꿔 재개한 설정 이력 |
| [Qwen Colab](experiments/colab/) | 초기 Qwen 실행기와 T4용 CUDA 12.8 노트북 |
| [M3](experiments/colab/m3/README.md) | 기본 A와 프롬프트 B·C 비교, 분석 HTML, 원본 ZIP 두 개. A는 동일 기록이므로 한 번만 집계한다. |
| [M4·M5](experiments/colab/m4_m5/) | 상시·선택 호출 노트북과 실행기, 파일럿 결과, 저장된 출력으로 분기를 재검토하는 코드 |
| [M5-v2](experiments/colab/m5_v2/) | 최종 실험 진입점, 분기 비교, T4·CPU 원자료, 검증기, 분석 HTML |
| [노트북 CPU](experiments/colab/m5_v2/Ryzen.md) | Ryzen 7 7735U에서 후보를 고정한 8개 발화의 스레드·캐시 비교 |
| [진단 기록](results/diagnostics/) | EXAONE 2건과 중단한 M5 CPU 15건. 완주 조건의 성적에서는 제외한다. |
| [UI 데모](demo/) | 브라우저에서 오디오와 화면을 조작하는 별도 프로토타입 |

## 새로 실행하기

최종 Qwen 실험은 [DriveScript_M5_v2.ipynb](experiments/colab/m5_v2/DriveScript_M5_v2.ipynb)에서 시작한다. 기본 장치는 T4다. Colab CPU 결과만 재현하려면 첫 설정 셀에서 `DEVICES = ["cpu"]`, `METHODS = ["M1", "M2", "M5-v2"]`, `CHECK_PILOT = False`로 지정한다. 새 실행은 별도 TAG를 쓴다. CPU의 모델 호출에는 수십 초가 걸릴 수 있다. 원본 노트북의 실행 출력은 제거하고 자료를 분리했다. [상세 실행법](experiments/colab/m5_v2/README.md)을 참조한다.

## 원자료의 범위

- 기존 [저장소](https://github.com/autojjangs/IVI-Voice-Control/tree/343a5f45baae3752307aec61866ba3f74c3f2ae9)의 `Embedding_test.md`에서 초기 E5와 GPT의 문항별 첫 판정과 시간 중앙값을 읽었다. 해당 두 조건의 호출별 JSON은 없어 500회 수치는 문서 집계값을 인용했다. 기존 문서의 재집계 명령은 해당 원자료를 확보하거나 다시 측정한 후에만 쓸 수 있다. API 재측정은 키와 별도 비용이 필요하다.
- `ref_` 열은 과거 실험의 첫 판정·시간 중앙값이다. 나머지 열은 해당 실행의 1회 기록이다. `success`는 목표 상태 일치, `wrong_state`는 실행 후 불일치, `clarify`는 재질문, `blocked`는 실행 차단이다. 시간은 검색부터 실행 전 검증까지며 실제 음성 인식과 차량 응답시간은 포함하지 않는다.
- M5 CPU 15건은 중단 시점의 원본 ZIP에서 해당 조건만 분리했다. 중복되는 M1·M2·M5-v2의 240개 기록이 완주본과 같은지 대조했다. 이 폴더의 숫자는 비교 점수로 사용하지 않는다.
- 모델 가중치, 실행 파일, 비밀키, 캐시, 음원, 실차 시연 영상은 공개용 묶음에서 제외했다. 영상은 별도 발표 파일에 들어 있다.

기존 저장소와 합칠 때는 압축 안의 `DriveScript_GitHub` **내부**를 저장소 루트에 맞춘다. `E5-embedding`과 `experiments`가 같은 깊이에 있어야 한다. 기존 README와 로컬 변경은 먼저 비교한다. 공개 전 `git status --short`와 `git diff --cached --stat`으로 반영 범위를 확인한다.
