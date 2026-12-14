# M3 · EXAONE 단독

가상 차량의 전체 상태와 7개 기능 명세, 발화 원문을 EXAONE에 매번 전달한다. E5와 인자 추출 규칙 없이 실행한다.

실행 전 상위 폴더의 `start_exaone.cmd`를 한 번 실행해 서버를 켜 둔다.

이 폴더의 `run.cmd`를 더블클릭하면 예문 4개를 점검한다. PowerShell에서 아래 명령으로 평가 세트를 선택할 수 있다.

```powershell
.\run.cmd --suite v2 --repeats 1
.\run.cmd --suite v3 --repeats 5
```

결과는 이 폴더의 `results/<데이터셋>_<반복수>x_<태그>/`에 저장된다. v3를 5회씩 실행하면 `results/v3_5x_base/summary.csv`에 요약값이 나온다.

[실험 전체 안내](../README.md) · [조건별 코드](method.py)
