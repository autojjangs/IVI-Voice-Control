# M5 · 선택적 Hybrid

M4와 같은 후보를 사용한다. 여러 절, 부정·보존 표현, 여러 기기명, 규칙 재질문 또는 검증 차단 시 EXAONE을 호출한다. 나머지는 규칙으로 처리한다. 점수와 후보 간격 조건은 --min-score와 --min-gap을 지정한 경우만 적용한다.

실행 전 상위 폴더의 `start_exaone.cmd`를 한 번 실행해 서버를 켜 둔다. E5는 기존 프로젝트의 `E5-embedding/setup_embedding.ps1`로 준비한다.

이 폴더의 `run.cmd`를 더블클릭하면 예문 4개를 점검한다. PowerShell에서 아래 명령으로 평가 세트를 선택할 수 있다.

```powershell
.\run.cmd --suite v2 --repeats 1
.\run.cmd --suite v3 --repeats 5
```

결과는 이 폴더의 `results/<데이터셋>_<반복수>x_<태그>/`에 저장된다. v3를 5회씩 실행하면 `results/v3_5x_base/summary.csv`에 요약값이 나온다.

[실험 전체 안내](../README.md) · [조건별 코드](method.py)
