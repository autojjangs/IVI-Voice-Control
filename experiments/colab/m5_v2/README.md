# DriveScript · M5-v2 분기 실험

이 폴더는 기존 M5를 보존하면서 재질문 여부로 Qwen 호출을 결정하는 비교 조건을 추가한다. [T4 실험 분석](T4.md)에서 파일럿과 신규 80문항을 구분해 확인할 수 있다.

## VS Code Colab

1. 저장소 루트 기준으로 `experiments/colab/m5_v2/DriveScript_M5_v2.ipynb`를 연다.
2. 연결된 Colab Python 커널을 선택한다. 첫 설정 셀에서 필요한 장치만 선택한다. T4만 쓰려면 `DEVICES = ["cuda"]`, CPU 전용이면 `DEVICES = ["cpu"]`다. 배포 노트북의 기본값은 T4만 실행한다. CPU 기록을 재현할 때는 METHODS = ["M1", "M2", "M5-v2"], CHECK_PILOT = False로 바꾼다. Colab의 CPU 전용 Qwen 추론은 오래 걸릴 수 있다. GPU 런타임에 CPU만 사용해도 해당 런타임의 할당은 유지된다.
3. 기본값은 파일럿 20문항에서 M5-v2를 한 번 점검하고 신규 80개에 M1, M2, M5-v2, M5를 순서대로 한 번씩 적용한다. 개발 문항을 건너뛰려면 `CHECK_PILOT = False`로 설정한다.
4. **Run All**을 누른다. 동일한 태그와 설정으로 실행하면 남아 있는 문항별 기록을 확인하고 재개한다. 새 반복 실험은 새 태그로 구분한다. 같은 경로와 태그를 두 세션에서 동시에 사용하지 않는다.
5. 각 단계의 ZIP은 기본적으로 `/content/DriveScript_Colab/output`에 저장한다. 세션 종료 전에 내려받는다. 노트북 출력에도 원본 ZIP을 포함한다. GitHub에는 결과를 지운 노트북을 권장한다.

M5-v2는 규칙이 실행 계획을 생성하면 그 계획을 사용한다. 규칙이 재질문을 반환할 때만 후보 집합을 Qwen에 보낸다. 규칙이 차단한 요청은 차단 상태를 유지한다. 검증과 실행은 시뮬레이터 안에서 처리한다. 애매한 발화에서 필요 이상의 동작을 만들 수 있으므로 실제 차량에 연결하는 코드는 포함하지 않는다.

## 저장한 결과 검증

이 폴더로 이동해 아래 명령을 실행한다. Windows와 Linux에서 Python 3.10 이상으로 동작한다. 검증에는 인터넷, GPU, 모델 파일이 필요 없다. ZIP 내부의 실행 코드는 불러오지 않는다. 실행기 안에 해시와 함께 고정한 평가 자료를 사용한다.

```bash
python verify_m5_v2.py results/DriveScript_QwenC_3b6ed4a291_v2_1x_k5_cuda_cuda_trial1.zip results/DriveScript_QwenC_3b6ed4a291_new80_1x_k5_cuda_cuda_trial1.zip results/DriveScript_QwenC_3b6ed4a291_new80_1x_k5_cpu_cpu_trial1.zip
```

검증 스크립트는 기본 실험 구성에 맞춰져 있다. 저장된 검색 결과와 모델 원문으로 분기, 계획, 최종 상태 판정을 다시 확인한다. 원본 판단 시간을 재집계한다. 새로 추론한 시간을 기존 결과에 덮어쓰지 않는다.

## 직접 실행

Linux x86-64에서 이 폴더로 이동한 뒤 실행한다. GPU 방식은 CUDA 지원 PyTorch가 필요하다. 기본 노트북은 E5와 Qwen을 각각 지정한 동일 장치에서 사용한다.

```bash
python run_m5_v2.py M1 M2 M5-v2 M5 --suite new80 --repeats 1 --slm-device cuda --e5-device cuda --save local --tag trial1
python run_m5_v2.py M1 M2 M5-v2 --suite new80 --repeats 1 --slm-device cpu --e5-device cpu --save local --tag trial1
```

## 결과 폴더

| 폴더 | 포함 내용 |
|---|---|
| M1_TFIDF | 문자 TF-IDF와 규칙 |
| M2_E5_Rules | E5와 규칙 |
| M5_Selective_Hybrid | 기존 분기 조건 |
| M5_v2_Clarify_Only | 재질문 분기 조건 |
| comparison | 조건 및 유형별 요약, Qwen 호출, 문항별 원문과 짝비교 |

각 방식의 `results/<run_id>/`가 장치와 평가 세트별로 나뉜다. `comparison/<run_id>/policy_pairs.csv`에서 delta_vs_M5가 1이면 M5-v2만 성공했고 −1이면 기존 M5만 성공했다. `by_case.csv`에 생성 원문과 실행 결과가 있다. 모델 가중치는 제외했다. 이 폴더의 results에 검증한 결과 ZIP이 있다.
