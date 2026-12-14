# DriveScript · Windows 노트북에서 Qwen 실행하기

[요약 및 해석](ryzen_results/CPU.md) · [발화별 비교표](ryzen_results/DriveScript_Ryzen_CPU.html) · [원자료 CSV](ryzen_results/latency.csv) · [조건별 요약 CSV](ryzen_results/summary.csv)

ZIP을 저장소 루트에 풀면 이 문서와 코드는 `experiments/colab/m5_v2/` 아래에 놓인다. 기존 M5-v2 T4 패키지와 `run_m5_v2.py` 및 신규 80문항 T4 참조 ZIP을 공유한다. GitHub에 올리기 전 기존 파일을 수정한 경우 변경분을 먼저 확인한다. 이 패키지로 실험을 단독 실행할 수도 있다.

## 기존 결과만 검증하기

Python 3.10 이상에서 이 문서가 있는 폴더로 이동한다. 모델과 GPU 없이 아래 명령을 실행하면 각 조건의 입력, 후보 기능, 원문, 판정과 측정값을 대조하고 요약표를 다시 만든다. 추론 자체는 다시 실행하지 않는다.

```powershell
python compare_ryzen.py --out verified
```

검증에는 `results/`의 T4 ZIP과 `ryzen_results/`의 기록이 필요하다. `colab_cpu.json`은 80개를 완료한 Colab CPU M5-v2 실험에서 같은 발화만 뽑은 기록이다. 스냅샷을 남긴 시점의 완료 건수와 원본 SHA-256도 담고 있다. 각 조건의 `config.json`에는 기기 및 모델 정보, `cases.json`에는 실제 응답과 판정이 있다. `request_sha`는 요청 본문을 동일한 JSON 형식으로 직렬화해 계산한다. 캐시 조건에서 달라지는 설정은 `cache_prompt`다.

## 같은 발화로 다시 측정하기

1. [Qwen 공식 모델 파일](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf)과 [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171)의 Windows x64 실행 환경을 준비한다. 모델, 실행 파일, 개인 경로가 든 서버 로그는 패키지에서 제외했다.
2. Python 표준 라이브러리로 실행한다. 사용자 다운로드 폴더의 모델과 PATH 또는 WinGet의 llama-server를 자동 탐색한다. 다른 위치라면 `--model`과 `--server`로 경로를 전달한다.
3. 아래 두 명령을 차례대로 실행한다. `trial2`는 예시다. 같은 실험을 한 번 더 측정할 때는 새 출력 폴더를 사용한다. 완료된 조건은 기존 결과를 읽는다.

```powershell
python ryzen.py --select eight --threads 8 4 2 --output trial2
python ryzen.py --select eight --threads 8 --cache-prompt --output trial2
python compare_ryzen.py --root trial2 --out trial2
```

기본 측정은 저장된 문항 다음부터 이어진다. 캐시 조건은 직전 입력에 영향을 받으므로 중단된 경우 새 폴더에서 처음부터 실행한다. `--select first`는 첫 발화 1개, `screen`은 유형별 첫 발화 4개, `eight`는 유형별 첫 2개씩 8개, `all`은 T4에서 Qwen을 호출한 47개다. 요약 스크립트는 `eight` 전용이다. 포함된 분석 자료는 원래 노트북 결과를 기준으로 작성했다.

## 시간과 성공 판정

- 신규 80문항에서 저장한 E5 후보와 초기 차량 상태로 M5-v2 요청을 재구성하고 실제 Qwen에 전송한다. 같은 발화를 두 번 측정해 평균을 내는 방식이 아니며, 각 조건에서 문항마다 한 번씩 처리한다.
- CPU 전용 llama.cpp는 루프백에서만 동작한다. 컨텍스트 8192, 병렬 슬롯 1, temperature 0, seed 42, 출력 상한 512토큰, JSON 스키마를 쓴다. 추론과 배치 스레드 수는 일치시켰다. 각 조건에서 서버를 새로 시작해 예열한 뒤 측정한다. 캐시 조건에는 예열 발화에서 재사용 가능한 공통 입력도 포함된다.
- `model_ms`는 Qwen HTTP 호출 시간이다. `prompt_ms`와 `generation_ms`는 서버가 보고한 입력 처리 및 출력 생성 시간이다. 노트북의 `decision_ms`는 저장된 후보를 조회하므로 실제 E5를 포함하는 전체 지연 측정에 사용할 수 없다.
- 각 발화는 동일한 초기 상태에서 시뮬레이션한다. 성공 여부는 목표 상태와 실행 결과로 판정했다. 실제 차량이나 휴대폰은 조작하지 않는다.
- 평가 소스는 임시 폴더에 풀어 실행한다. 결과를 커밋할 때 대용량 모델과 서버 로그를 제외한다. 저장소에서 `results/*.zip`을 무시하는 경우 T4 참조 ZIP은 패키지에서 따로 보관하거나 `--archive`로 명시할 수 있다.
