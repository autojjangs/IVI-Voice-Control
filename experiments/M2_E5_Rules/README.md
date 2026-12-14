# M2 · E5-small + 규칙

multilingual-e5-small로 절마다 상위 5개 기능을 고른 뒤 공통 규칙으로 실행 인자를 정한다. ONNX Runtime 연산 스레드는 2개로 고정한다.

EXAONE 서버 없이 실행할 수 있다. E5는 기존 프로젝트의 `E5-embedding/setup_embedding.ps1`로 준비한다.

이 폴더의 `run.cmd`를 더블클릭하면 예문 4개를 점검한다. PowerShell에서 아래 명령으로 평가 세트를 선택할 수 있다.

```powershell
.\run.cmd --suite v2 --repeats 1
.\run.cmd --suite v3 --repeats 5
```

결과는 이 폴더의 `results/<데이터셋>_<반복수>x_<태그>/`에 저장된다. v3를 5회씩 실행하면 `results/v3_5x_base/summary.csv`에 요약값이 나온다.

[실험 전체 안내](../README.md) · [조건별 코드](method.py)
