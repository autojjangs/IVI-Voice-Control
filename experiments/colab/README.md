> 초기 범용 Qwen 실행기 안내다. T4에서 드라이버와 CUDA 13.5의 PTX 호환 오류가 발생한 초기판이므로 M3의 A 조건을 확인하려면 [CUDA 12.8판](DriveScript_Qwen_T4_CUDA128.ipynb)을 사용한다. 최종 Qwen 비교와 저장 결과는 [최상위 안내](../../README.md)를 따른다.

# DriveScript · 차량 음성 명령 실험
**Qwen2.5-1.5B-Instruct · Q4_K_M GGUF**　|　VS Code × Google Colab　|　M1–M5

1. VS Code에서 이 노트북을 열고 우측 상단 **Select Kernel → Colab → New Colab Server**를 누른 후 사용 가능한 GPU를 선택한다.
2. 설정을 그대로 두고 **Run All**을 누르면 M3의 20문항 파일럿을 진행한다. 같은 Colab 서버에 있는 Qwen 파일은 검증 후 재사용한다. 실행 파일과 모델은 필요할 때 자동으로 내려받는다.
3. 본 실험은 아래 설정 셀의 `SUITE`를 `"v3"`로 바꾸고 `SAVE = "drive"`를 지정한다. 설정 셀과 5절의 실행 셀을 다시 실행한다. Drive 연결 창이 뜨면 본인 계정으로 진행한다. 미리 연결하려면 **Ctrl+Shift+P → Colab: Mount Google Drive to Server...**가 추가한 셀을 실행한다.

| 조건 | 처리 방식 | 기본 연산 장치 |
|---|---|---|
| M1 | 문자 2~4그램 TF-IDF 검색과 규칙 | CPU |
| M2 | multilingual-e5-small 검색과 규칙 | ONNX Runtime 자동 선택 |
| M3 | 전체 7개 기능을 Qwen에 제공 | CUDA |
| M4 | 발화의 절마다 E5 상위 K개를 구한 후 합쳐서 Qwen에 제공 | E5 자동 선택, Qwen CUDA |
| M5 | E5와 규칙으로 먼저 판단하고 복합 요청, 부정·보존 표현, 다중 기기 등에서 Qwen 호출 | E5 자동 선택, Qwen CUDA |

가상 차량 상태만 변경한다. 모든 조건은 매 문항마다 새로운 상태에서 시작한다. 정답은 실행이 끝난 후 채점에만 사용한다.

**T4 호환 수정판 · r2**　llama.cpp에는 CUDA 12.8 배포판을 사용한다. PyTorch에 13.x가 표시되어도 그대로 둔다. 서버가 실제 토큰을 생성하는지 먼저 확인하며 점검 요청은 채점과 지연시간에서 제외한다. 새 결과 경로에 `r2`를 붙여 이전 실행 기록을 보존한다.

## 1. 실험 설정

| 실행 목적 | METHODS | SUITE | REPEATS |
|---|---|---|---|
| 설치와 동작 확인 | 전체 | `"smoke"` | `None` → 4건씩 |
| Qwen 단독 파일럿 | `["M3"]` | `"v2"` | `None` → 20건 |
| SLM을 쓰는 조건만 | `["M3", "M4", "M5"]` | `"v3"` | `None` → 500건씩 |
| 전체 비교 | 전체 | `"v3"` | `None` → 총 2,500건 |

**출력 방식**　`"schema"`는 현재 상태와 기능 명세에서 허용된 ID와 인자 형식을 만들고 JSON 생성을 제한한다. `"json"`은 기존 일반 JSON 출력 조건을 유지한다. 모델 교체 효과를 볼 때에는 같은 출력 방식과 장치를 사용한다. 두 방식 모두 원래 시스템 프롬프트와 512토큰 제한을 사용한다.

**저장 방식**　`"auto"`는 이미 연결된 Drive를 우선 사용한다. `"drive"`는 Drive가 필요하고, `"local"`은 런타임에만 보관한다. GPU를 지정했는데 Qwen의 GPU 사용을 확인할 수 없으면 중단한다. E5의 실제 공급자는 비교표에 기록한다.

## 5. 실행과 결과 확인

- 실행 중 각 조건에서 예상 잔여 시간과 최근 처리 상태를 표시한다. 동일 설정을 재실행하면 기존 문항을 건너뛴다. 설정이 바뀌거나 처음부터 재측정하려면 `TAG`에 새 이름을 쓴다. 같은 이름을 여러 런타임에서 동시에 실행하지 않는다.
- 런타임에는 문항별로, Drive에는 10건마다 그리고 정상 종료·중단 처리 시점에 저장한다. 세션이 갑자기 삭제되면 마지막 Drive 저장 이후의 문항은 재실행될 수 있다.
- 결과 ZIP은 **Drive의 MyDrive/DriveScript_Colab** 또는 **/content/DriveScript_Colab/output**에 생성된다. 로컬 저장이면 런타임 종료 전에 VS Code 설정에서 Colab의 실험 기능인 Server Mounting을 켜고 **Ctrl+Shift+P → Colab: Mount Server To Workspace...**로 연결한 뒤 ZIP을 PC에 복사한다. 파일이 보이지 않으면 탐색기를 새로 고친다.
- `comparison/<실행명>/summary.csv`에는 완료한 조건만 포함한다. `first_pct`는 1회차 최종 상태 일치율, `first_bad_json`은 1회차 JSON 오류·잘림 건수, `median_ms`와 `p95_ms`는 전체 반복의 판단 시간이다. 예열, 모델 로드, 실행·채점, 파일 저장은 판단 시간에서 제외한다. `slm_call_pct`는 전체 처리 중 Qwen 호출 비율이다.
- `조건별 폴더/results/<실행명>`에 설정, 문항별 기록, 전체 및 작업별 요약을 저장한다. 실패 문항이 있으면 `errors.csv`에서 출력 원문, 누락된 기능 ID, 실제 상태 변화를 확인한다.

## GitHub에 정리하기

저장소 루트에 압축을 풀면 `experiments/colab` 아래에 노트북과 같은 로직의 Python 실행 파일이 생긴다. 둘 중 하나만 실행한다. 기존 Windows 실험과 파일 경로를 공유하지 않는다. VS Code Colab에서는 노트북만 열면 된다.

Linux x64에 Python 3.11 이상과 CUDA 지원 PyTorch가 있는 경우 아래 명령으로 같은 실험을 실행할 수 있다. 가상환경을 권장한다.

```bash
python experiments/colab/run_qwen.py M3 --suite v2 --profile schema
python experiments/colab/run_qwen.py M3 M4 M5 --suite v3 --repeats 5 --tag base
python experiments/colab/run_qwen.py --suite v3 --slm-device cpu --e5-device cpu --profile json --tag cpu
```

실행 파일과 노트북 모두 평가용 스냅샷을 내장한다. 별도 모델, 사용자 계정, 개인 경로, 이전 측정 결과는 묶음에 포함하지 않는다. 결과 ZIP에 들어 있는 방법별 폴더와 comparison 폴더를 experiments/colab/results 아래에 두면 실행 코드와 구분하기 쉽다.

### 재현 정보

[평가 코드와 데이터](https://github.com/autojjangs/IVI-Voice-Control/tree/343a5f45baae3752307aec61866ba3f74c3f2ae9/E5-embedding) · [공식 GGUF와 체크섬](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/main/qwen2.5-1.5b-instruct-q4_k_m.gguf) · [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) · [VS Code Colab 가이드](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)

실제 모델 파일은 포함하지 않는다. 첫 실행 때 해당 조건의 모델을 받는다. CUDA 12.8 배포판이 작동하지 않으면 nvcc와 cmake가 있는 환경에서 GPU에 맞춘 빌드를 시도한다. 첫 빌드에는 시간이 걸릴 수 있다. `config.json`의 `engine.target`과 `gpu`에서 실제 실행 조건을 확인할 수 있다. 서버 로그는 `/content/DriveScript_Colab/qwen-server-cuda-12.8.log`에 남는다. 서버는 런타임 내 127.0.0.1에서만 동작하며 실행이 끝나면 종료한다. Windows CPU와 Colab GPU의 지연시간은 분리해 보고한다.
