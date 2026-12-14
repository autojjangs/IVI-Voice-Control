# M1 · 문자 단위 TF-IDF + 규칙

7개 기능의 이름, 설명, 목적을 문자 2~4-gram으로 표현한다. 코사인 유사도 상위 5개에 M2와 같은 규칙을 적용한다. scikit-learn이 있으면 사용하고, 없으면 같은 식을 구현한 표준 라이브러리 버전을 사용한다. 실제 사용한 구현은 config.json에 기록된다.

EXAONE 서버 없이 실행할 수 있다.

이 폴더의 `run.cmd`를 더블클릭하면 예문 4개를 점검한다. PowerShell에서 아래 명령으로 평가 세트를 선택할 수 있다.

```powershell
.\run.cmd --suite v2 --repeats 1
.\run.cmd --suite v3 --repeats 5
```

결과는 이 폴더의 `results/<데이터셋>_<반복수>x_<태그>/`에 저장된다. v3를 5회씩 실행하면 `results/v3_5x_base/summary.csv`에 요약값이 나온다.

[실험 전체 안내](../README.md) · [조건별 코드](method.py)
