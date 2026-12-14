# M4 · E5 + EXAONE

E5가 절마다 찾은 상위 K개 기능의 합집합을 EXAONE에 전달한다. 모든 문항에서 한 번씩 호출한다. 기본 K는 5이며 --k 3 등으로 바꿀 수 있다.

실행 전 상위 폴더의 `start_exaone.cmd`를 한 번 실행해 서버를 켜 둔다. E5는 기존 프로젝트의 `E5-embedding/setup_embedding.ps1`로 준비한다.

이 폴더의 `run.cmd`를 더블클릭하면 예문 4개를 점검한다. PowerShell에서 아래 명령으로 평가 세트를 선택할 수 있다.

```powershell
.\run.cmd --suite v2 --repeats 1
.\run.cmd --suite v3 --repeats 5
```

결과는 이 폴더의 `results/<데이터셋>_<반복수>x_<태그>/`에 저장된다. v3를 5회씩 실행하면 `results/v3_5x_base/summary.csv`에 요약값이 나온다.

[실험 전체 안내](../README.md) · [조건별 코드](method.py)
