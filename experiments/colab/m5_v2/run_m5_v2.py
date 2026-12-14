import base64, copy, csv, hashlib, importlib, importlib.util, io, json
import math, os, platform, re, shutil, socket, statistics, subprocess, sys, tarfile
import tempfile, time, urllib.request, urllib.error, zipfile
from http.client import HTTPException
from collections import Counter
from pathlib import Path

PROJECT = "autojjangs/IVI-Voice-Control"
COMMIT = "343a5f45baae3752307aec61866ba3f74c3f2ae9"
CHECKSUMS = {
    "benchmark_v2.py": "d0afbcf71cda9550681b5a68f776ad7634c24c3d767a3894dbba501a43a641ac",
    "server.py": "b508271e65ca2019f010ffd81dc70e27268a042ff4f96d47aace38cd3b90e2b5",
    "rule_planner.py": "e16f68715fbdf1bf0bbf45c845c016e7ba7d7dfbf8269d5b98c5de12fabadca6",
    "embedding_search.py": "1fa0a3a54ea3ba760041e71a25e3b1e9bab2c853a90f4f3c17db6d205f1bf450",
    "capabilities_expanded.json": "3a3cc2f890718153ff93c398a3702a1967bda9298e6fa72adda096490c6085ba",
    "initial_state_expanded.json": "27d00b1a6d370620681c652866adaa6e41812037b881db7354b5a79889c6ec26",
    "eval_text_v2.json": "c588882d9246ce95e671fcb486bb591a5c9fc08dfb833d75d4a54d3d10f075d4",
    "eval_text_v3.json": "d9e09422255891af3542405dcef02e68f45a99b15d96d49acc734a3d1f8ae042"
}
VERSION = "d8b75ba55cbfda07"
FOLDERS = {"M1":"M1_TFIDF", "M2":"M2_E5_Rules", "M3":"M3_SLM",
           "M4":"M4_E5_SLM", "M5":"M5_Selective_Hybrid", "M5-v2":"M5_v2_Clarify_Only"}
GEN_METHODS = {"M3","M4","M5","M5-v2"}
E5_METHODS = {"M2","M4","M5","M5-v2"}

def sha_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()

def get_file(url, path, digest=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and path.stat().st_size and (not digest or sha_file(path)==digest):
        return path
    last=None
    for delay in (0,2,5):
        time.sleep(delay)
        temp=path.with_name(path.name+".part")
        try:
            fresh=url
            if delay and url.startswith("https://huggingface.co/"):
                fresh+=f"?download=true&retry={int(time.time())}"
            req=urllib.request.Request(fresh, headers={"User-Agent":"DriveScript-colab/1.0"})
            with urllib.request.urlopen(req,timeout=120) as source,temp.open("wb") as dest:
                shutil.copyfileobj(source,dest,length=2**20)
                length=source.headers.get("Content-Length")
            if length and int(length)!=temp.stat().st_size:
                raise ValueError(f"불완전한 파일: {path.name}")
            if not temp.stat().st_size or (digest and sha_file(temp)!=digest):
                raise ValueError(f"파일 해시 불일치: {path.name}")
            temp.replace(path)
            return path
        except (OSError,ValueError,HTTPException) as e:
            last=e
    raise RuntimeError(f"다운로드 실패: {path.name}. 네트워크를 확인하고 다시 실행하세요.") from last

def load_project(root):
    """Only load the eight pinned inputs; ignore any unrelated modules named server."""
    global bench, planner, embed, server, IDS, SOURCE
    SOURCE=root/"source"/COMMIT/"E5-embedding"
    SOURCE.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))) as z:
        for name,sha in CHECKSUMS.items():
            data=z.read(name)
            if fingerprint(data)!=sha:raise ValueError(f"내장 평가 파일 검증 실패: {name}")
            path=SOURCE/name
            if not path.is_file() or sha_file(path)!=sha:atomic_write(path,data)
    names=["server","embedding_search","rule_planner","benchmark_v2"]
    previous={k:sys.modules.pop(k) for k in names if k in sys.modules}
    old=os.environ.get("DRIVESCRIPT_VEHICLE_MODE")
    sys.path.insert(0,str(SOURCE))
    try:
        os.environ["DRIVESCRIPT_VEHICLE_MODE"]="expanded"
        bench=importlib.import_module("benchmark_v2")
        server=bench.server
        embed=importlib.import_module("embedding_search")
        planner=importlib.import_module("rule_planner")
        IDS=planner.TASK_IDS
        assert all(Path(sys.modules[k].__file__).resolve().parent==SOURCE.resolve() for k in names)
        assert len(IDS)==7 and {x["id"] for x in bench.CATALOG}==IDS
    finally:
        sys.path.pop(0)
        for k in names:sys.modules.pop(k,None)
        sys.modules.update(previous)
        if old is None:os.environ.pop("DRIVESCRIPT_VEHICLE_MODE",None)
        else:os.environ["DRIVESCRIPT_VEHICLE_MODE"]=old

def provision(methods, slm_device, e5_device):
    if set(methods)-set(FOLDERS) or len(set(methods))!=len(methods) or not methods:
        raise ValueError("METHODS에서 M1~M5, M5-v2 중 중복 없이 한 개 이상 선택하세요.")
    if slm_device not in ("cuda","cpu") or e5_device not in ("auto","cuda","cpu"):
        raise ValueError("장치 옵션을 확인하세요.")
    gpu=None
    if (set(methods)&GEN_METHODS and slm_device=="cuda") or (set(methods)&E5_METHODS and e5_device!="cpu"):
        try:
            import torch
            if torch.cuda.is_available():
                i=torch.cuda.current_device()
                gpu=dict(name=torch.cuda.get_device_name(i),
                         cc="".join(map(str,torch.cuda.get_device_capability(i))),
                         torch_cuda=str(torch.version.cuda))
        except (ImportError,RuntimeError,OSError):
            pass
    if not gpu and ((set(methods)&GEN_METHODS and slm_device=="cuda") or
                    (set(methods)&E5_METHODS and e5_device=="cuda")):
        raise RuntimeError("CUDA GPU가 없습니다. VS Code에서 Select Kernel → Colab → New Colab Server에서 GPU를 선택하세요.")
    return gpu

def ensure_pkg(name,spec):
    if importlib.util.find_spec(name) is None:
        subprocess.run([sys.executable,"-m","pip","install","-q","--disable-pip-version-check",spec],check=True)
        importlib.invalidate_caches()

def project_paths(save, work):
    work=Path(work).resolve()
    work.mkdir(parents=True,exist_ok=True)
    drive=Path("/content/drive/MyDrive")
    if save not in ("auto","drive","local"):
        raise ValueError("SAVE는 auto, drive, local 중 선택하세요.")
    if save=="drive" and not drive.is_dir():
        if "google.colab" not in sys.modules and not Path("/content").is_dir():
            raise RuntimeError("Colab 런타임에서 Google Drive를 연결하세요.")
        from google.colab import drive as gdrive
        gdrive.mount("/content/drive")
        if not drive.is_dir():raise RuntimeError("Google Drive 연결을 확인하세요.")
    persist=save!="local" and drive.is_dir()
    results=(drive/"DriveScript_Colab" if persist else work/"output")
    results.mkdir(parents=True,exist_ok=True)
    print("결과 폴더",results)
    if not persist:print("런타임 로컬 저장입니다. 종료 전에 결과 ZIP을 내려받으세요.")
    return work, results
PILOT_SHA="e40a37a9d9d6f9f26230cba828816dd81d7656d4630e0a4e24d415112042d709"
C_PROMPT_SHA="5ed1a348340d60c2463cd0c145a9cfaec3d2705ab58241a8a56ecf830e050ae7"
PILOT_REF={
  "1-1": [
    "success",
    "wrong_state"
  ],
  "1-2": [
    "success",
    "blocked"
  ],
  "1-3": [
    "success",
    "success"
  ],
  "1-4": [
    "success",
    "wrong_state"
  ],
  "1-5": [
    "success",
    "wrong_state"
  ],
  "2-1": [
    "success",
    "success"
  ],
  "2-2": [
    "success",
    "wrong_state"
  ],
  "2-3": [
    "success",
    "wrong_state"
  ],
  "2-4": [
    "success",
    "success"
  ],
  "2-5": [
    "success",
    "success"
  ],
  "3-1": [
    "success",
    "success"
  ],
  "3-2": [
    "clarify",
    "success"
  ],
  "3-3": [
    "success",
    "success"
  ],
  "3-4": [
    "success",
    "success"
  ],
  "3-5": [
    "clarify",
    "wrong_state"
  ],
  "4-1": [
    "clarify",
    "blocked"
  ],
  "4-2": [
    "success",
    "wrong_state"
  ],
  "4-3": [
    "success",
    "wrong_state"
  ],
  "4-4": [
    "wrong_state",
    "wrong_state"
  ],
  "4-5": [
    "success",
    "wrong_state"
  ]
}
RUNNER_ID="3b6ed4a291"

# IVI-Voice-Control · E5-embedding의 평가용 파일 8개 (ZIP, Base64)
BUNDLE = (
    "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"
)

def _retry(operation):
    """Only retry a replace/open, never repeat an append that might have succeeded."""
    for delay in (0.04, 0.08, 0.16, 0.32, 0.5, 0.7, 1.0, 1.2, 1.5):
        try:
            return operation()
        except PermissionError:
            time.sleep(delay)
    return operation()


def atomic_write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                     suffix=".tmp", delete=False) as stream:
        stage = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        _retry(lambda: stage.replace(path))
    except PermissionError as exc:
        raise RuntimeError(f"파일 교체가 계속 거부됩니다. {path}\n"
                         f"새 파일은 {stage}에 보관했습니다. 파일 사용을 종료한 뒤 같은 명령으로 재개하세요.") from exc


def save_json(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, separators=(",", ":"),
                                  allow_nan=False).encode("utf8"))


def save_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buf.getvalue().encode("utf-8-sig"))

def has_log(path):
    return any(p.exists() for p in [path, path.with_suffix(".tmp"), path.with_suffix(".journal")])


def load_rows(path, mode, cases, repeats):
    rows = json.loads(path.read_bytes()) if path.exists() else []
    if not isinstance(rows, list):
        raise RuntimeError(f"로그가 배열 형식이 아닙니다. {path}")
    tmp = path.with_suffix(".tmp")
    if tmp.exists():
        try:
            candidate = json.loads(tmp.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError):
            if not path.exists():
                raise RuntimeError(f"임시 파일이 불완전합니다. 원본을 보관합니다. {tmp}")
            print(f"불완전한 임시 파일을 남겨 두고 확정 기록으로 재개합니다. {tmp}")
        else:
            if not isinstance(candidate, list):
                raise RuntimeError(f"임시 파일의 형식이 잘못되었습니다. {tmp}")
            n = min(len(candidate), len(rows))
            if rows[:n] != candidate[:n]:
                raise RuntimeError(f"원본과 임시 기록이 다릅니다. 두 파일을 그대로 보관합니다. {tmp}")
            if len(candidate) > len(rows):
                print(f"기존 임시 기록 {len(candidate) - len(rows)}건 복구", flush=True)
                rows = candidate

    journal = path.with_suffix(".journal")
    if journal.exists():
        data = journal.read_bytes()
        complete = data.rfind(b"\n") + 1
        for line in data[:complete].splitlines():
            entry = json.loads(line)
            pos, row = entry["position"], entry["row"]
            if type(pos) is not int or not 0 <= pos <= len(rows) or (pos < len(rows) and row != rows[pos]):
                raise RuntimeError(f"누락되거나 충돌한 기록이 있습니다. {journal}")
            if pos == len(rows):
                rows.append(row)
        if complete < len(data):
            # Retain the entire input before discarding an interrupted final line.
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", suffix=".tmp",
                                             delete=False) as backup:
                backup.write(data)
            atomic_write(journal, data[:complete])
            print("마지막 미완성 기록은 백업하고 해당 문항만 다시 측정합니다.")
    expected = [(i, c) for i in range(1, repeats + 1) for c in cases]
    if len(rows) > len(expected):
        raise RuntimeError(f"평가 문항 수를 초과한 기록입니다. {path}")
    for row, (i, case) in zip(rows, expected):
        if (not isinstance(row, dict) or row.get("method") != mode or row.get("repeat") != i
                or row.get("id") != case["id"] or row.get("text") != case["text"]
                or row.get("task") != case["task"] or type(row.get("correct")) is not bool
                or not {"ms", "status", "route", "trace"}.issubset(row)):
            raise RuntimeError(f"실험 조건이나 문항 순서가 다릅니다. {path}")
    return rows


def append_row(path, position, row):
    entry = {"position": position, "row": row}
    data = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    journal = path.with_suffix(".journal")
    with _retry(lambda: journal.open("ab")) as log:
        log.write(data.encode("utf8") + b"\n")
        log.flush()
        os.fsync(log.fileno())


def commit_rows(path, rows):
    if not rows:
        return
    save_json(path, rows)
    # Only retire the write-ahead log once the snapshot has been published.
    # A locked journal is safe to replay because positions and row values are checked.
    try:
        path.with_suffix(".journal").unlink(missing_ok=True)
    except PermissionError:
        pass

SMOKE = [
    dict(id="S1", task="음량·공조", text="음악 볼륨을 9로 설정해 줘.",
         initial_overrides={}, expected={"set":{"audio.volume":9}}),
    dict(id="S2", task="블루투스", text="갤럭시 S23은 남겨 두고 아이폰 13만 등록 해제해 줘.",
         initial_overrides={}, expected={"remove_device_ids":["BT03"]}),
    dict(id="S3", task="후석 취침", text="후석 취침 모드를 해제해 줘. 듣던 음악은 그대로 두고.",
         initial_overrides={"audio.rear_sleep":True,"audio.playing":True},
         expected={"set":{"audio.rear_sleep":False}}),
    dict(id="S4", task="복합 명령", text="에어컨을 켜고 음악 볼륨을 6으로 맞춰 줘.",
         initial_overrides={}, expected={"set":{"climate.ac":True, "audio.volume":6}})
]

def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False)
def fingerprint(data):
    return hashlib.sha256(data).hexdigest()
def elapsed(start):
    return round((time.perf_counter()-start)*1000, 3)

def preview(vehicle, decision, allowed):
    plan = decision.get("plan") if isinstance(decision,dict) else None
    actions = plan.get("actions") if isinstance(plan,dict) else None
    if isinstance(actions,list) and any(not isinstance(a,dict) or not isinstance(a.get("id"),str)
                                       or a["id"] not in allowed for a in actions):
        return {"status":"blocked","reason":"허용 기능 밖의 동작"}
    try:
        return vehicle.decision(decision)
    except (AttributeError,OverflowError,TypeError,ValueError) as exc:
        return {"status":"blocked","reason":str(exc)}

def summary(mode, rows, n, repeats):
    first=[r for r in rows if r["repeat"]==1]
    times=sorted(r["ms"] for r in rows)
    calls=[r for r in rows if r["route"]=="slm"]
    def count(status):return sum(r["status"]==status for r in first)
    def average(token):
        values=[r["trace"].get("usage",{}).get(token) for r in calls]
        values=[v for v in values if v is not None]
        return round(statistics.mean(values),2) if values else ""
    return dict(method=mode,complete=len(rows)==n*repeats,first_n=len(first),first_success=count("success"),
                first_pct=round(100*count("success")/len(first),3),first_wrong=count("wrong_state"),
                first_clarify=count("clarify"),first_blocked=count("blocked"),
                first_bad_json=sum(bool(r["trace"].get("invalid_json_or_truncated")) for r in first),
                all_success=sum(r["correct"] for r in rows),all_n=len(rows),
                median_ms=round(statistics.median(times),3),mean_ms=round(statistics.mean(times),3),
                p95_ms=times[math.ceil(.95*len(times))-1],slm_calls=len(calls),
                slm_call_pct=round(100*len(calls)/len(rows),3),
                mean_prompt_tokens_per_call=average("prompt_tokens"),
                mean_completion_tokens_per_call=average("completion_tokens"))

def terms(text):
    text=re.sub(r"\s\s+"," ",text.lower())
    return Counter(text[i:i+n] for n in range(2,5) for i in range(len(text)-n+1))

class TFIDF:
    def __init__(self,catalog,backend="auto"):
        self.entries=catalog
        docs=[" · ".join(dict.fromkeys([c["name"],c["description"],*c.get("goals",[])]))
              for c in catalog]
        self.backend="stdlib"
        if backend!="stdlib":
            try:
                import sklearn
                from sklearn.feature_extraction.text import TfidfVectorizer
            except ImportError:
                if backend=="sklearn":
                    raise SystemExit("scikit-learn을 설치하거나 --tfidf-backend stdlib를 지정하세요.")
            else:
                self.backend="sklearn-"+sklearn.__version__
                self.vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(2,4),smooth_idf=True,norm="l2")
                self.matrix=self.vectorizer.fit_transform(docs)
                return
        docs=[terms(d) for d in docs]
        df=Counter(t for doc in docs for t in doc)
        self.idf={t:1+math.log((1+len(docs))/(1+freq)) for t,freq in df.items()}
        self.matrix=[self.vector(doc) for doc in docs]

    def vector(self,counts):
        vec={t:n*self.idf[t] for t,n in counts.items() if t in self.idf}
        norm=math.sqrt(sum(v*v for v in vec.values())) or 1
        return {t:v/norm for t,v in vec.items()}

    def search(self,text,top_k=5,candidate_ids=None):
        if self.backend=="stdlib":
            q=self.vector(terms(text))
            scores=[sum(x*doc.get(t,0) for t,x in q.items()) for doc in self.matrix]
        else:
            scores=(self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        hits=[{"id":c["id"],"name":c["name"],"score":float(score)}
              for c,score in zip(self.entries,scores) if candidate_ids is None or c["id"] in candidate_ids]
        hits.sort(key=lambda x:-x["score"])
        return {"candidates":hits[:top_k]}

def prepare_e5(work,device,gpu):
    print("E5 임베딩 모델 준비",flush=True)
    prefer_cuda=bool(device!="cpu" and gpu)
    ensure_pkg("numpy","numpy>=1.26,<3")
    ensure_pkg("tokenizers","tokenizers>=0.21,<1")
    if prefer_cuda:
        import torch
        try:
            spec="onnxruntime-gpu>=1.27,<2" if gpu["torch_cuda"].startswith("13.") else "onnxruntime-gpu==1.23.2"
            ensure_pkg("onnxruntime",spec)
        except subprocess.CalledProcessError:
            if device=="cuda":raise
            print("E5 CUDA 패키지를 설치할 수 없어 E5만 CPU로 실행합니다.")
    ensure_pkg("onnxruntime","onnxruntime>=1.23.2,<2")
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    dest=work/"models"/"multilingual-e5-small"/embed.REVISION
    for name in ("tokenizer.json","model.onnx"):
        get_file(f"https://huggingface.co/{embed.MODEL_ID}/resolve/{embed.REVISION}/onnx/{name}",dest/name)
    e=embed.CapabilitySearch(server.CAT["capabilities"])
    e.np=np
    e.tokenizer=Tokenizer.from_file(str(dest/"tokenizer.json"))
    e.tokenizer.enable_truncation(max_length=512)
    e.tokenizer.enable_padding(pad_id=e.tokenizer.token_to_id("<pad>"),pad_token="<pad>")
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1
    cuda=prefer_cuda and "CUDAExecutionProvider" in ort.get_available_providers()
    def load_session(cuda):
        providers=(["CUDAExecutionProvider"] if cuda else [])+["CPUExecutionProvider"]
        e.session=ort.InferenceSession(str(dest/"model.onnx"),opt,providers=providers)
        texts=["passage: "+" · ".join(dict.fromkeys([x["name"],x["description"],*x.get("goals",[])]))
               for x in e.entries]
        e.vectors=np.concatenate([e._encode(texts[i:i+8]) for i in range(0,len(texts),8)])
        e.search("차량 설정",5,IDS)
    try:load_session(cuda)
    except Exception as exc:
        if not cuda or device=="cuda":raise
        print("E5 CUDA 초기화 실패. E5만 CPU로 전환합니다.",str(exc)[:160])
        load_session(False)
    provider=e.session.get_providers()[0]
    if device=="cuda" and provider!="CUDAExecutionProvider":
        raise RuntimeError("E5가 GPU를 인식하지 못했습니다. 새 GPU 런타임 또는 E5_DEVICE='auto'를 사용하세요.")
    if device=="cpu" and e.session.get_providers()!=["CPUExecutionProvider"]:
        raise RuntimeError("CPU 전용 E5 세션이 아닙니다.")
    print("E5",provider,ort.__version__,flush=True)
    return e,dict(runtime=ort.__version__,provider=provider,model=embed.MODEL_ID,revision=embed.REVISION)

def rule_preview(v, text, snap, find):
    out=planner.interpret(text,snap,find,scope="tasks")
    return preview(v,out["decision"],IDS)

from types import SimpleNamespace
from contextlib import contextmanager, ExitStack
import unicodedata

MODEL_REPO="Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_FILE="qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_SHA="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
ALIAS="Qwen2.5-1.5B-Instruct-Q4_K_M"
BUILD="b13171"
LLAMA_SHA="88405c1afe4557e6e90e078650d94d61a3a568aa"
LLAMA_CUDA="12.8"

def cuda_release(device):
    # 독립 프로세스의 배포판을 torch.version.cuda에서 추론하지 않는다.
    return "cuda-"+LLAMA_CUDA+"-" if device=="cuda" else ""

def server_error(log):
    """스택 끝부분보다 앞에 출력되는 CUDA 오류 원문을 우선 보여준다."""
    if not log.is_file():return f"로그 파일 없음 {log}"
    lines=log.read_text(errors="replace").splitlines()
    pattern=r"CUDA (?:error|failure)|unsupported toolchain|no kernel image|out of memory|failed to|error while loading|GGML_ASSERT|current device:|cannot open shared object"
    errors=[line for line in lines if re.search(pattern,line,re.I)]
    selected=errors[:12] if errors else lines[-14:]
    return "\n".join(selected)[:2600]

def gpu_banner(gpu):
    try:
        row=subprocess.run(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],
                           text=True,capture_output=True,timeout=8).stdout.splitlines()[0].strip()
    except (OSError,IndexError,subprocess.TimeoutExpired):
        row=gpu["name"]
    print(f"GPU · {row} · sm_{gpu['cc']} · PyTorch CUDA {gpu['torch_cuda']} · llama.cpp CUDA {LLAMA_CUDA}",flush=True)

def run_logged(cmd,log,env=None):
    with log.open("ab") as f:
        result=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        raise RuntimeError(f"{cmd[0]} 실패. {log}\n"+tail(log))

def tail(path):
    with path.open("rb") as f:
        f.seek(max(0,path.stat().st_size-2200))
        return f.read().decode(errors="replace")

def locate_binary(base,device):
    binary=next((b for b in base.rglob("llama-server") if b.is_file()),None)
    if not binary:raise RuntimeError("llama-server 바이너리가 없습니다.")
    binary.chmod(binary.stat().st_mode | 0o100)
    folders=[binary.parent,*sorted({f.parent for f in base.rglob("*.so*")})]
    for site in sys.path:
        if site and "packages" in site:
            folders+=list((Path(site)/"nvidia").glob("*/lib"))
            folders+=list((Path(site)/"nvidia").glob("cu*/lib*/"))
            folders.append(Path(site)/"torch"/"lib")
    folders.append(Path("/usr/local/cuda/lib64"))
    env=os.environ.copy()
    if device=="cpu":
        env["CUDA_VISIBLE_DEVICES"]=""
    # 이전 노트북에서 진단용으로 설정한 값을 새 서버에 전달하지 않는다.
    env.pop("GGML_CUDA_DISABLE_FUSION",None)
    env.pop("GGML_CUDA_PDL",None)
    env["LD_LIBRARY_PATH"]=":".join(dict.fromkeys([str(p) for p in folders if p.is_dir()]+
                                      [env.get("LD_LIBRARY_PATH","")])).strip(":")
    test=subprocess.run([str(binary),"--list-devices"],env=env,cwd=binary.parent,timeout=60,
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if test.returncode or (device=="cuda" and "CUDA0" not in test.stdout):
        raise RuntimeError("llama.cpp 장치 확인 실패\n"+test.stdout[-800:])
    return str(binary),env

def install_llama(work,device,gpu,native=False):
    if sys.platform!="linux" or platform.machine() not in {"x86_64","amd64"}:
        raise RuntimeError("VS Code의 Colab Linux x64 커널을 선택하세요.")
    cuda=device=="cuda"
    flavor=cuda_release(device)
    home=work/"engine"/BUILD
    home.mkdir(parents=True,exist_ok=True)
    local=home/("build-real-"+(gpu["cc"] if cuda else "cpu"))
    if not native:
        base=home/(flavor+"x64")
        url="https://github.com/ggml-org/llama.cpp/releases/download/"+BUILD+"/"
        asset=f"llama-{BUILD}-bin-ubuntu-{flavor}x64.tar.gz"
        for prefix in (["","cudart-"] if cuda else [""]):
            target=base/("libs" if prefix else "bin")
            if not (target/".ready").exists():
                print("llama.cpp 준비",prefix+asset,flush=True)
                archive=get_file(url+prefix+asset,home/(prefix+asset))
                target.mkdir(parents=True,exist_ok=True)
                with tarfile.open(archive) as t:
                    t.extractall(target,filter="data")
                (target/".ready").touch()
            try:
                return locate_binary(base,device)
            except (OSError,RuntimeError) as exc:
                if not cuda or prefix or "GLIBC_" in str(exc):raise
                print("CUDA 12.8 공유 라이브러리를 함께 준비합니다.",flush=True)
    if cuda and (not shutil.which("nvcc") or not shutil.which("cmake")):
        raise RuntimeError("이 런타임에 nvcc 또는 cmake가 없어 GPU 전용 빌드를 할 수 없습니다.")
    if (local/"bin/llama-server").is_file():
        try:return locate_binary(local/"bin",device)
        except (OSError,RuntimeError):pass
    print("런타임에 맞춰 llama-server를 빌드합니다. 첫 실행에는 시간이 걸릴 수 있습니다.",flush=True)
    src=home/"src"
    log=home/"build.log"
    if not (src/"CMakeLists.txt").is_file():
        archive=get_file(f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_SHA}",home/"src.tar.gz")
        with tarfile.open(archive) as t:t.extractall(home,filter="data")
        (home/("llama.cpp-"+LLAMA_SHA)).rename(src)
    opts=["-DCMAKE_BUILD_TYPE=Release","-DLLAMA_BUILD_SERVER=ON","-DLLAMA_BUILD_TOOLS=ON",
          "-DLLAMA_BUILD_UI=OFF","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF",
          "-DLLAMA_OPENSSL=OFF","-DGGML_CUDA="+("ON" if cuda else "OFF")]
    if cuda:
        cc=gpu["cc"]
        if not re.fullmatch(r"[0-9]{2,3}",cc):raise ValueError("GPU 아키텍처 번호가 올바르지 않습니다.")
        opts+=["-DCMAKE_CUDA_ARCHITECTURES="+cc+"-real"]
        ver=subprocess.check_output(["nvcc","--version"],text=True)
        release=re.search(r"release (\d+)\.(\d+)",ver)
        if release and tuple(map(int,release.groups()))<(13,5):
            opts+=["-DGGML_CUDA_CCCL_VERSION=v3.4.3"]
    run_logged(["cmake","-S",src,"-B",local,*opts],log)
    run_logged(["cmake","--build",local,"--target","llama-server","-j","2"],log)
    return locate_binary(local/"bin",device)

def http(port,endpoint,payload=None,timeout=240):
    req=urllib.request.Request(f"http://127.0.0.1:{port}/"+endpoint,
             None if payload is None else encode(payload).encode("utf8"),
             {"Content-Type":"application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"llama.cpp HTTP {e.code} "+e.read().decode(errors="replace")[:700]) from e

def on_gpu(proc,log):
    data=log.read_text(errors="replace")
    if re.search(r"offloaded\s+[1-9]\d*/\d+\s+layers to GPU",data,re.I):return True
    try:
        p=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory",
                          "--format=csv,noheader,nounits"],text=True,capture_output=True,timeout=8)
        return bool(re.search(rf"^\s*{proc.pid},\s*[1-9]\d*",p.stdout,re.M))
    except (OSError,subprocess.TimeoutExpired):return False

@contextmanager
def start_qwen(binary,env,gguf,device,gpu,log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    args=[binary,"-m",str(gguf),"--alias",ALIAS,"--host","127.0.0.1","--port",str(port),
          "-t","2","-tb","2","-c","8192","-np","1","--jinja","--no-webui"]
    args+=(["--device","CUDA0","-ngl","999"] if device=="cuda" else ["--device","none","-ngl","0"])
    with log.open("wb") as out:
        proc=subprocess.Popen(args,cwd=Path(binary).parent,env=env,stdout=out,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+180
        while time.monotonic()<deadline and proc.poll() is None:
            try:
                if http(port,"health",timeout=2).get("status")=="ok":break
            except (OSError,ValueError,RuntimeError):pass
            time.sleep(0.5)
        else:raise RuntimeError(f"Qwen 서버 시작 실패 (exit={proc.poll()}). {log}\n"+server_error(log))
        models=http(port,"v1/models")["data"]
        if len(models)!=1 or models[0]["id"]!=ALIAS:raise RuntimeError(f"Qwen 모델명 불일치: {models}")
        if device=="cuda" and not on_gpu(proc,log):
            raise RuntimeError("GPU 오프로딩을 확인할 수 없습니다. "+str(log)+"\n"+server_error(log))
        # 장치 목록을 통과해도 실제 커널 실행 중 실패할 수 있다. 이 호출은 측정에서 제외한다.
        try:
            check=http(port,"v1/chat/completions",dict(model=ALIAS,max_tokens=1,temperature=0,
                       messages=[{"role":"user","content":"OK"}],stream=False),timeout=90)
            if not check.get("choices"):raise RuntimeError("모델 점검 응답이 비어 있습니다.")
        except (OSError,RuntimeError,ValueError,HTTPException) as exc:
            raise RuntimeError(f"추론 점검 실패. {exc}\n"+server_error(log)) from exc
        print(ALIAS,"·",gpu["name"] if device=="cuda" else "CPU",flush=True)
        yield port
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

@contextmanager
def qwen_server(work,device,gpu):
    if device=="cuda":gpu_banner(gpu)
    print("Qwen 공식 GGUF 확인 · 기존 파일은 SHA-256 검증 후 재사용",flush=True)
    gguf=get_file(f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}",
                  work/"models"/MODEL_FILE,MODEL_SHA)
    errors=[]
    engine=None
    with ExitStack() as running:
        for native in (False,True):
            label=("sm_"+gpu["cc"] if device=="cuda" else "cpu") if native else cuda_release(device).rstrip("-") or "cpu"
            log=work/("qwen-server-"+RUNNER_ID+"-"+label+".log")
            if log.exists():
                log.replace(work/("qwen-server-"+RUNNER_ID+"-"+label+"-previous.log"))
            try:
                binary,env=install_llama(work,device,gpu,native=native)
                port=running.enter_context(start_qwen(binary,env,gguf,device,gpu,log))
            except (OSError,RuntimeError,tarfile.TarError,subprocess.SubprocessError,HTTPException) as exc:
                detail=f"{label} · {exc}"
                errors.append(detail)
                print(detail,flush=True)
                if native or "out of memory" in detail.lower():break
                print("사전 빌드가 작동하지 않아 이 런타임 전용 빌드를 시도합니다.",flush=True)
                continue
            engine=dict(target=label,build=BUILD,binary_sha256=sha_file(Path(binary)),native=native)
            print(f"서버 점검 통과 · {label} · {log}",flush=True)
            break
        if engine is None:
            raise RuntimeError("Qwen 시작 실패. 아래 첫 오류를 확인하세요.\n"+"\n".join(errors))
        # 실험이 시작된 뒤의 예외는 호출자에서 처리한다. 자동 재시도 범위는 서버 초기화뿐이다.
        yield port,engine

PROMPT = (
    '가상 차량 명령을 해석한다. 아래 기능 ID와 인자 규격만 사용한다. JSON 객체 한 개로 응답한다. '
    '출력은 {"decision":"plan","plan":{"actions":[{"id":"기능ID","args":{}}],'
    '"intent_type":"configuration 또는 operation","expected_revision":현재revision}} '
    '또는 {"decision":"clarify","message":"질문"} 이다. '
    '복합 요청은 하나의 계획에 담고 언급하지 않은 설정과 기존 기기는 보존한다. '
    '변화량을 생략한 음량 올림/내림은 ±3이다. SYNC가 켜지면 한 좌석 온도 설정이 양쪽에 반영된다. '
    '마지막 연결 이후 경과일은 last_seen_days이다. 등록 시 발화의 기기 이름을 사용한다.'
)

DEFAULTS=dict(temperature=0,seed=42,max_tokens=512,stream=False,cache_prompt=False)

def object_spec(**props):
    return {"type":"object","properties":props,"required":list(props),"additionalProperties":False}

def decision_schema(functions,snap):
    # 스키마는 현재 상태와 후보 기능 명세만 사용한다.
    choices=[]
    for fn in functions:
        arguments={}
        for key,spec in fn["parameters"].items():
            t=spec["type"]
            if t=="integer":
                field={"type":"integer","minimum":spec["min"],"maximum":spec["max"]}
            elif t=="array":
                ids=[d["id"] for d in snap["state"]["bluetooth"]["devices"]]
                if not ids:break
                field={"type":"array","items":{"type":"string","enum":ids},"minItems":1}
            else:
                field={"type":t}
            arguments[key]=field
        else:
            choices.append(object_spec(id={"const":fn["id"]},args=object_spec(**arguments)))
    clarify=object_spec(decision={"const":"clarify"},message={"type":"string"})
    if not choices:return clarify
    actions={"type":"array","minItems":1,"items":{"anyOf":choices}}
    plan=object_spec(actions=actions,intent_type={"type":"string","enum":["configuration","operation"]},
                     expected_revision={"const":snap["revision"]})
    return {"anyOf":[object_spec(decision={"const":"plan"},plan=plan),clarify]}

def request_body(text,snap,allowed,profile):
    functions=[f for f in bench.CATALOG if f["id"] in allowed]
    payload=dict(functions=functions,snapshot=snap,text=text)
    fmt={"type":"json_object"}
    if profile=="schema":fmt["schema"]=decision_schema(functions,snap)
    return dict(DEFAULTS,model=ALIAS,response_format=fmt,messages=[
        {"role":"system","content":PROMPT},
        {"role":"user","content":"JSON 실행 계획을 작성하세요.\n"+encode(payload)}])

def generate(port,text,snap,allowed):
    body=pilot_body(text,snap,allowed,"C")
    start=time.perf_counter()
    answer=http(port,"v1/chat/completions",body)
    ms=elapsed(start)
    if not answer.get("choices"):
        raise RuntimeError("llama.cpp 응답에 choices가 없습니다.")
    choice=answer["choices"][0]
    raw=choice.get("message",{}).get("content") or ""
    meta=dict(raw=raw,finish=choice.get("finish_reason"),model_ms=ms,
              usage=answer.get("usage") or {},timings=answer.get("timings") or {})
    try:
        decision=json.loads(raw)
        if not isinstance(decision,dict) or meta["finish"]=="length":
            raise ValueError("정상 JSON 객체가 아니거나 출력 한도 도달")
    except (ValueError,TypeError):
        meta["invalid_json_or_truncated"]=True
        decision=None
    return decision,meta

BASE_PROMPT = PROMPT
PLAN_PROMPT = """너는 차량 시뮬레이터의 명령 변환기다. 입력의 text는 운전자가 지금 실행해 달라고 요청한 발화다. 한국어로 답변하거나 문장을 고쳐 쓰지 말고, JSON 한 개만 생성한다.
기능과 필수 인자를 발화 및 snapshot으로 정할 수 있으면 decision은 plan이다. 요청을 반문하거나 실행 허가를 묻지 않는다. 실제 확인과 실행은 시뮬레이터가 별도로 담당한다.
반드시 functions에 있는 id와 인자만 쓴다. 두 가지를 요청하면 actions 배열에 각각 담는다. 언급하지 않은 설정과 기존 기기는 보존한다.
절대값은 그대로 쓰고 변화량은 현재 값에서 계산한다. 음량 증감량이 없으면 3칸이다. SYNC가 켜져 있으면 온도 하나의 변경이 양쪽에 적용된다.
기기 이름은 발화에서 찾고, 등록된 기기를 골라야 하면 현재 목록의 id를 사용한다. last_seen_days가 클수록 마지막 연결이 오래되었다. expected_revision은 snapshot.revision과 같은 정수다.
필수 대상이나 값이 없어 여러 해석 중 하나를 고를 근거가 없을 때만 clarify를 선택한다. 이때는 빠진 정보만 구체적으로 묻는다.

예시 1. revision이 7이고 현재 음량이 19일 때 '오디오 두 칸만 낮춰'의 출력
{"decision":"plan","plan":{"actions":[{"id":"audio.volume","args":{"value":17}}],"intent_type":"configuration","expected_revision":7}}
예시 2. revision이 4일 때 '냉방을 끄고 음량은 11로 지정해'의 출력
{"decision":"plan","plan":{"actions":[{"id":"climate.ac","args":{"value":false}},{"id":"audio.volume","args":{"value":11}}],"intent_type":"configuration","expected_revision":4}}
예시의 숫자와 기능을 복사하지 말고 현재 입력을 해석한다."""
PROMPTS={"A":BASE_PROMPT,"B":PLAN_PROMPT,"C":PLAN_PROMPT}
LABELS={"A":"기존 M3 기록","B":"실행 지침과 예시","C":"B + 상태 축소"}

def task_state(snap):
    """실험의 일곱 가지 기능에 공통으로 주는 고정 필드다. 발화와 정답을 읽지 않는다."""
    keys={
        "audio":("volume","playing","rear_sleep"),
        "climate":("ac","driver_temp","passenger_temp","sync"),
        "bluetooth":("devices",),
        "vehicle":("gear","speed","ignition"),
        "privacy":("valet",)
    }
    state={section:{key:snap["state"][section][key] for key in names} for section,names in keys.items()}
    return {"state":state,"revision":snap["revision"]}

def pilot_body(text,snap,allowed,variant):
    body=request_body(text,snap,allowed,"schema")
    body["messages"][0]["content"]=PROMPTS[variant]
    if variant=="C":
        intro,payload=body["messages"][1]["content"].split("\n",1)
        payload=json.loads(payload)
        payload["snapshot"]=task_state(snap)
        body["messages"][1]["content"]=intro+"\n"+encode(payload)
    return body

def retrieve(text, find, k):
    parts=planner.clauses(unicodedata.normalize("NFKC",text).strip()) or [text]
    allowed={item["id"] for q in parts for item in find(q)["candidates"][:k]}
    return parts,allowed

def high_risk(text, parts):
    reasons = []
    if len(parts)>1:
        reasons.append("multiple_clauses")
    if re.search(r"말고|하지\s*마|지\s*말|지\s*마|말아|빼고|제외|남겨|유지|그대로|건드리지|안\s*되|않", text):
        reasons.append("negation_or_preservation")
    if len(planner.PHONE.findall(text))>1:
        reasons.append("multiple_devices")
    return reasons


def triggers(text,parts,ranking,options):
    reasons=high_risk(text,parts)
    for hits in ranking.values():
        if options.min_gap is not None and hits[0]["score"]-hits[1]["score"]<options.min_gap:
            reasons.append("low_margin")
        if options.min_score is not None and hits[0]["score"]<options.min_score:
            reasons.append("low_score")
    return sorted(set(reasons))

def evaluate(case, mode, cycle, search, model_call, args, preview_only=False):
    v = server.Vehicle()
    for k,value in case["initial_overrides"].items():
        server.setpath(v.state,k,copy.deepcopy(value))
    before = copy.deepcopy(v.state)
    text = case["text"]
    start = time.perf_counter()
    snap = v.snapshot()
    cache = {}
    search_ms = 0.0
    def find(q,top_k=5,candidate_ids=None):
        nonlocal search_ms
        if q not in cache:
            tic = time.perf_counter()
            cache[q] = search(q,top_k=5,candidate_ids=IDS)["candidates"]
            search_ms += elapsed(tic)
        return {"candidates":cache[q][:top_k]}
    allowed = set(IDS)
    route, reasons, trace, rule_status, pre = "rule", [], {}, None, None
    retrieved = mode in ("M4","M5","M5-v2")
    if retrieved:
        parts,allowed = retrieve(text,find,args.k)
    if mode in ("M1","M2","M5","M5-v2"):
        if mode=="M5":
            reasons=triggers(text,parts,cache,args)
        if not reasons:
            pre=rule_preview(v,text,snap,find)
            rule_status=pre["status"]
            if mode=="M5-v2" and rule_status=="clarify":
                reasons.append("rule_clarify")
            if mode=="M5" and not pre.get("token"):
                reasons.append("rule_"+pre["status"])
    if mode in ("M3","M4") or reasons:
        route = "slm"
        decision,trace = model_call(text,snap,allowed)
        pre = preview(v,decision,allowed)
    ms = elapsed(start)
    if preview_only:
        choice="plan" if pre.get("token") else pre["status"]
        return dict(method=mode,id=case["id"],text=text,route=route,decision=choice,triggers="|".join(reasons),
                    actions=encode(pre.get("resolved_actions",[])),raw=trace.get("raw",""),reason=pre.get("message") or pre.get("reason"))
    executed = bool(pre.get("token")) and v.execute(pre["token"],True)["status"]=="executed"
    # No reference to the answer until routing and execution have finished.
    expected = case["expected"]
    correct = executed and bench.grade(before,v.state,expected)
    status = "success" if correct else "wrong_state" if executed else pre["status"]
    required = set(expected.get("set",{}))
    if expected.get("add_device_names"):required.add("bluetooth.register")
    if expected.get("remove_device_ids"):required.add("bluetooth.forget")
    missing = sorted(required-allowed) if retrieved else []
    return dict(id=case["id"],task=case["task"],text=text,repeat=cycle,method=mode,
                ms=ms,search_ms=round(search_ms,3),correct=correct,executed=executed,
                status=status,reason=pre.get("message") or pre.get("reason"),
                route=route,triggers=sorted(set(reasons)),rule_status=rule_status,
                actions=pre.get("resolved_actions",[]),diff=server.diff(before,v.state),
                candidates=cache,model_ids=sorted(allowed) if route=="slm" else [],
                retrieved_ids=sorted(allowed) if retrieved else [],
                extra_volume=executed and "audio.volume" not in required and any(a["id"]=="audio.volume" for a in pre.get("resolved_actions",[])),
                missing_expected_ids=missing,trace=trace)

EXTRA = ["연결 목록에서 기기를 하나 삭제해 줘.", "오디오 볼륨을 조정해 줘."]

def get_cases(suite):
    if suite=="smoke":return copy.deepcopy(SMOKE)
    v2=json.loads((SOURCE/"eval_text_v2.json").read_bytes())["cases"]
    v3=json.loads((SOURCE/"eval_text_v3.json").read_bytes())["cases"]
    keys=lambda data:{v["id"] for v in data}
    texts=lambda data:{v["text"] for v in data}
    if len(v2)!=20 or len(v3)!=100 or len(keys(v2))!=20 or len(keys(v3))!=100:
        raise ValueError("데이터셋 크기 또는 ID 오류")
    if not all(v in v3 for v in v2) or fingerprint(encode(v2).encode())!=PILOT_SHA:
        raise ValueError("v2와 v3의 중복 문항 또는 기준 해시를 확인하세요.")
    holdout=[v for v in v3 if v["id"] not in keys(v2)]
    if len(holdout)!=80 or texts(holdout)&texts(v2) or len(texts(holdout))!=80:
        raise ValueError("신규 80문항에 파일럿 문항이 섞였거나 중복이 있습니다.")
    if sorted(Counter(v["task"] for v in holdout).values())!=[20]*4:
        raise ValueError("신규 80문항 유형 비율 오류")
    return {"v2":v2,"new80":holdout,"v3":v3}[suite]

def preflight(work):
    load_project(work)
    pil=get_cases("v2")
    fresh=get_cases("new80")
    assert len(pil)==20 and len(fresh)==80
    assert fingerprint(PLAN_PROMPT.encode())==C_PROMPT_SHA
    snap=server.Vehicle().snapshot()
    allow={"audio.rear_sleep","climate.ac","bluetooth.forget"}
    body=pilot_body("차량 설정을 변경해 줘.",snap,allow,"C")
    shown=json.loads(body["messages"][1]["content"].split("\n",1)[1])
    assert set(shown)=={"snapshot","text","functions"}
    assert shown["snapshot"]==task_state(snap) and "derived" not in shown["snapshot"]
    assert {x["id"] for x in shown["functions"]}==allow
    assert body["messages"][0]["content"]==PLAN_PROMPT
    assert body["response_format"]["schema"]==decision_schema(shown["functions"],snap)
    assert len(body["response_format"]["schema"]["anyOf"])==2
    assert body["model"]==ALIAS and LLAMA_CUDA=="12.8"
    print("검증 완료 · M3-C 지침 · JSON 스키마 · v2 20건 / 신규 80건 (중복 0건)")
    print("Qwen2.5-1.5B-Instruct Q4_K_M · 실험 코드",RUNNER_ID)

def do_checks(mode,search,call,options):
    rows=[]
    for i,t in enumerate(EXTRA,1):
        # 점검용 요청은 실행 전에 반환하며 정답 필드를 만들지 않는다.
        case=dict(id="check-"+str(i),task="모호한 요청",text=t,initial_overrides={})
        rows.append(evaluate(case,mode,1,search,call,options,preview_only=True))
    return rows

def stats(mode,rows,n,repeats):
    base=summary(mode,rows,n,repeats)
    first=[r for r in rows if r["repeat"]==1]
    attempted=[r for r in first if r["executed"]]
    def ratio(r):return round(100*sum(x['correct'] for x in r)/len(r),2) if r else ""
    def latency(r):return round(statistics.median(x["ms"] for x in r),3) if r else ""
    rules=[r for r in first if r["route"]=="rule"]
    slm=[r for r in first if r["route"]=="slm"]
    retr=mode in ("M4","M5","M5-v2")
    base.update(first_executed=len(attempted),first_rule_n=len(rules),first_slm_n=len(slm),
                first_rule_success_pct=ratio(rules),first_slm_success_pct=ratio(slm),
                rule_p50_ms=latency([r for r in rows if r['route']=='rule']),
                slm_p50_ms=latency([r for r in rows if r['route']=='slm']),
                first_extra_volume=sum(x["extra_volume"] for x in first),
                first_missing_ids_n=sum(bool(x["missing_expected_ids"]) for x in first) if retr else "",
                first_avg_candidates=round(statistics.mean(len(x["retrieved_ids"]) for x in first),2) if retr else "",
                all_pct=ratio(rows))
    return base

def compare_files(root,out,run_id,protocol,methods):
    table={}
    configs={}
    checks=[]
    for mode in methods:
        path=root/FOLDERS[mode]/"results"/run_id
        rows=read_json(path/"cases.json")
        cfg=read_json(path/"config.json")
        if cfg['protocol']!=protocol or cfg['method']!=mode:raise ValueError("결과 설정이 일치하지 않습니다.")
        if len(rows)!=protocol['num_cases']*protocol['repeats']:raise ValueError("조건이 완료되지 않았습니다.")
        configs[mode]=cfg
        table[mode]=rows
        if (path/"ambiguity_checks.json").is_file():
            checks+=read_json(path/"ambiguity_checks.json")
    files=[]
    def to_csv(name,records):
        if records:
            save_csv(out/name,records)
            files.append(out/name)
    if checks:to_csv("ambiguity_checks.csv",checks)
    long=[]
    routes=[]
    for m,rows in table.items():
        for row in rows:
            long.append(dict(id=row["id"],repeat=row["repeat"],task=row["task"],text=row["text"],method=m,
                status=row["status"],correct=row["correct"],executed=row["executed"],route=row["route"],
                triggers="|".join(row["triggers"]),rule_status=row["rule_status"],ms=row["ms"],
                search_ms=row["search_ms"],model_ms=row["trace"].get("model_ms",""),
                candidates="|".join(row["retrieved_ids"]),candidate_count=len(row["retrieved_ids"]),
                missing_expected_ids="|".join(row["missing_expected_ids"]),extra_volume=row["extra_volume"],
                actions=encode(row["actions"]),diff=encode(row["diff"]),reason=row["reason"],
                finish=row["trace"].get("finish",""),raw=row["trace"].get("raw","")))
        for route in ("rule","slm"):
            rr=[r for r in rows if r["route"]==route]
            if rr:
                routes.append(dict(method=m,route=route,n=len(rr),success=sum(r["correct"] for r in rr),
                      wrong_state=sum(r['status']=='wrong_state' for r in rr),
                      clarify=sum(r['status']=='clarify' for r in rr),blocked=sum(r['status']=='blocked' for r in rr),
                      p50_ms=round(statistics.median(r["ms"] for r in rr),3)))
    to_csv("routes.csv",routes)
    to_csv("by_case.csv",long)
    bymethod={m:{(r["id"],r["repeat"]):r for r in rows} for m,rows in table.items()}
    to_csv("policy_pairs.csv",match_methods(bymethod))
    pairs=[]
    if "M4" in table and "M5" in table:
        for key,x in bymethod["M4"].items():
            y=bymethod["M5"][key]
            verdict=("both_success" if x["correct"] else "both_failed") if x["correct"]==y["correct"] else ("M4_only" if x["correct"] else "M5_only")
            pairs.append(dict(id=x['id'],repeat=x["repeat"],task=x["task"],text=x["text"],pair=verdict,
                         M4=x["status"],M5=y['status'],M5_route=y['route'],M5_triggers='|'.join(y["triggers"]),
                         same_candidates=x["retrieved_ids"]==y["retrieved_ids"],
                         M4_ms=x["ms"],M5_ms=y["ms"],saved_ms=round(x["ms"]-y["ms"],3)))
        to_csv("paired.csv",pairs)
        if any(not r['same_candidates'] for r in pairs):
            print("주의 · 두 조건의 E5 후보가 다른 행이 있습니다. paired.csv를 확인하세요.")
        if any(configs['M4'][k]!=configs['M5'][k] for k in ('engine','gpu','e5','prompt','generation')):
            print("주의 · 두 조건의 장치 또는 추론 설정이 다릅니다. 속도 비교는 같은 조건으로 다시 측정하세요.")
    if protocol["dataset"]=="v2":
        refs=[]
        for row in next(iter(table.values())):
            if row["repeat"]!=1:continue
            i=row['id']
            refs.append(dict(id=i,text=row["text"],M1_previous=PILOT_REF[i][0],M3_C_previous=PILOT_REF[i][1],
                      **{m:lookup[(i,1)]['status'] for m,lookup in bymethod.items()}))
        to_csv("v2_with_references.csv",refs)
    elif protocol["dataset"]=="v3":
        groups=[]
        for m,rows in table.items():
            for subset,n,inside in [("v2",20,True),("new80",80,False)]:
                selected=[row for row in rows if (row["id"] in PILOT_REF)==inside]
                groups.append(dict(split=subset,**stats(m,selected,n,protocol["repeats"])))
        to_csv("split_summary.csv",groups)
    return files

def present(run):
    path=run["comparison"]
    if not path.exists():return
    def read(name):
        with (path.parent/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
    summary_rows=read("summary.csv")
    print("\n최종 상태 일치 기준 · 성공률은 첫 회차, 판단 시간과 호출률은 전체 반복")
    labels=dict(method="조건",first_success="성공",first_n="전체",first_pct="성공률(%)",first_wrong="불일치",
                first_clarify="재질문",first_blocked="차단",first_bad_json="JSON 오류",median_ms="중앙값(ms)",
                p95_ms="P95(ms)",slm_call_pct="Qwen 호출(%)",first_extra_volume="요청 외 음량 설정")
    pretty(summary_rows,labels)
    if (path.parent/"v2_with_references.csv").exists():
        refs=read("v2_with_references.csv")
        print("이전 v2 참고 기록 · M1",sum(r['M1_previous']=='success' for r in refs),"/20 · M3-C",sum(r['M3_C_previous']=='success' for r in refs),"/20")
    if (path.parent/"split_summary.csv").exists():
        print("문항 중복을 분리한 결과")
        pretty(read("split_summary.csv"),{"split":"구분",**labels})
    print("\n유형별 결과")
    pretty(read("by_task.csv"),dict(task="유형",method="조건",first_success="성공",first_n="전체",
          first_wrong="불일치",first_clarify="재질문",first_blocked="차단",slm_call_pct="Qwen 호출(%)"))
    if (path.parent/"policy_pairs.csv").exists():
        rows=[r for r in read("policy_pairs.csv") if r["repeat"]=="1"]
        for base in ("M2","M5"):
            if "delta_vs_"+base in rows[0]:
                diffs=Counter(int(r["delta_vs_"+base]) for r in rows)
                print("M5-v2와",base,"비교 · 추가 성공",diffs[1],"· 놓친 문항",diffs[-1])
    if (path.parent/"paired.csv").exists():
        pairs=[p for p in read("paired.csv") if p["repeat"]=="1"]
        cnt=Counter(p["pair"] for p in pairs)
        print("공통 성공",cnt['both_success'],"· M4만 성공",cnt['M4_only'],"· M5만 성공",cnt['M5_only'],"· 공통 실패",cnt['both_failed'])
        print("M5에서 규칙만 사용한 건수",sum(r['M5_route']=='rule' for r in pairs),"/",len(pairs))
        changed=[r for r in pairs if r['pair'].endswith('_only')]
        if changed:
            pretty(changed[:20],dict(id="번호",text="발화",M4="M4",M5="M5",M5_route="M5 경로"))
    if (path.parent/"ambiguity_checks.csv").exists():
        print("\n별도 점검 · 실제 실행과 점수 집계에서 제외")
        pretty(read("ambiguity_checks.csv"),dict(method="조건",text="발화",route="처리 경로",decision="판단",actions="제안 동작"))
    print("결과 ZIP",run["archive"])


def pretty(rows,columns):
    try:
        from IPython.display import display
        import pandas as pd
    except ImportError:
        for r in rows:print(" · ".join(f"{name} {r[col]}" for col,name in columns.items()))
    else:
        display(pd.DataFrame(rows)[list(columns)].rename(columns=columns))

def cpu_profile():
    details={"platform":platform.platform(),"llama_threads":2,"ort_intra_threads":2,
             "affinity":len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count()}
    for name,path in (("cpu","/proc/cpuinfo"),("quota","/sys/fs/cgroup/cpu.max")):
        src=Path(path)
        if src.is_file():
            s=src.read_text(errors="ignore")
            if name=="cpu":s=next((x.partition(":")[2] for x in s.splitlines() if x.startswith("model name")),platform.processor())
            details[name]=s.strip()
    return details

def match_methods(bymethod):
    result=[]
    if "M5-v2" not in bymethod:return result
    v2=bymethod["M5-v2"]
    for (cid,r),x in v2.items():
        if (x["route"]=="slm") != (x["rule_status"]=="clarify"):
            raise ValueError(f"재질문 분기 불일치 {cid}")
        row=dict(id=cid,repeat=r,task=x["task"],text=x["text"],rule_status=x["rule_status"],
                 v2_route=x["route"],v2_outcome=x["status"])
        for m,lookup in bymethod.items():
            other=lookup[(cid,r)]
            if m=="M2" and (other["rule_status"]!=x["rule_status"] or
                            (x["route"]=="rule" and other["status"]!=x["status"])):
                raise ValueError(f"M2와 M5-v2 규칙 판정 불일치 {cid}")
            if m=="M5" and x["retrieved_ids"]!=other["retrieved_ids"]:
                raise ValueError(f"M5와 M5-v2 후보 불일치 {cid}")
            row[m]=other["status"]
            row[m+"_ms"]=other["ms"]
            row[m+"_route"]=other["route"]
            if m!="M5-v2":row["delta_vs_"+m]=int(x["correct"])-int(other["correct"])
        result.append(row)
    return result

def display_archive(path):
    # Export the original ZIP as a notebook output for offline review.
    if path is None:return
    raw=path.read_bytes()
    digest=fingerprint(raw)
    print("결과",path.name,len(raw),"bytes · SHA256",digest,flush=True)
    if "ipykernel" in sys.modules:
        from IPython.display import display,HTML
        b64=base64.b64encode(raw).decode("ascii")
        display(HTML(f'<p><a download="{path.name}" href="data:application/zip;base64,{b64}">결과 ZIP 저장 · {path.name}</a></p>'))

def stage(device,suite,methods,tag,work="/content/DriveScript_Colab",save="local",repeats=1):
    print("설정",device,suite,methods,cpu_profile(),flush=True)
    res=run_batch(methods,suite=suite,repeats=repeats,tag=tag,profile="schema",
                  slm_device=device,e5_device=device,k=5,save=save,work=work)
    display_archive(res["archive"])
    present(res)
    return res


def report(mode, rows, cases, repeats, p):
    if not rows:return
    metrics=stats(mode,rows,len(cases),repeats)
    tasks=[]
    for task in dict.fromkeys(c["task"] for c in cases):
        subset=[r for r in rows if r["task"]==task]
        if subset:
            n=sum(c["task"]==task for c in cases)
            tasks.append(dict(task=task,**stats(mode,subset,n,repeats)))
    save_csv(p/"by_task.csv",tasks)
    save_csv(p/"summary.csv",[metrics])
    print(f"{mode} | {metrics['first_success']}/{metrics['first_n']} | p50 {metrics['median_ms']} ms"
          f" | SLM {metrics['slm_call_pct']}% | {p}",flush=True)

def read_json(p):
    return json.loads(p.read_bytes())

def export_run(root,run_id,protocol):
    out=root/"comparison"/run_id
    out.mkdir(parents=True,exist_ok=True)
    metrics,detail,artifacts,completed=[],[],[],[]
    for m,folder in FOLDERS.items():
        p=root/folder/"results"/run_id
        if not (p/"config.json").exists():continue
        cfg=read_json(p/"config.json")
        if cfg["protocol"]!=protocol:raise ValueError("다른 실행 조건이 섞였습니다. TAG를 변경하세요.")
        artifacts.extend(p/f for f in ("config.json","cases.json","by_task.csv","summary.csv","errors.csv","ambiguity_checks.json")
                         if (p/f).is_file())
        if not all((p/f).is_file() for f in ("summary.csv","by_task.csv","cases.json")):continue
        with (p/"summary.csv").open(encoding="utf-8-sig",newline="") as f:
            row=next(csv.DictReader(f))
        if row["complete"]!="True":continue
        if m in ("M4","M5","M5-v2") and protocol["dataset"]=="v2" and not (p/"ambiguity_checks.json").is_file():continue
        device=dict(slm_device=cfg.get("slm_device") or "",e5_provider=(cfg.get("e5") or {}).get("provider",""),
                    gpu=(cfg.get("gpu") or {}).get("name",""))
        completed.append(m)
        metrics.append({**row,**device})
        with (p/"by_task.csv").open(encoding="utf-8-sig",newline="") as f:
            detail.extend({**item,**device} for item in csv.DictReader(f))
    if not artifacts:return None
    for name,table in (("summary.csv",metrics),("by_task.csv",detail)):
        if table:
            save_csv(out/name,table)
            artifacts.append(out/name)
    if completed:artifacts.extend(compare_files(root,out,run_id,protocol,completed))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for p in artifacts:z.write(p,p.relative_to(root).as_posix())
    archive=root/("DriveScript_"+run_id+".zip")
    atomic_write(archive,buf.getvalue())
    return archive

def errors_csv(p,rows):
    failures=[dict(id=r["id"],repeat=r["repeat"],task=r["task"],text=r["text"],status=r["status"],
                   route=r["route"],reason=r["reason"],missing_ids="|".join(r["missing_expected_ids"]),
                   finish=r["trace"].get("finish"),raw=r["trace"].get("raw"),
                   diff=encode(r["diff"])) for r in rows if not r["correct"]]
    if failures:save_csv(p/"errors.csv",failures)

def recovery(file,local,mode,cases,repeats):
    saved=load_rows(file,mode,cases,repeats)
    if local==file:return saved
    local.parent.mkdir(parents=True,exist_ok=True)
    recent=load_rows(local,mode,cases,repeats)
    n=min(len(saved),len(recent))
    if saved[:n]!=recent[:n]:
        raise ValueError("Drive와 런타임 기록이 다릅니다. 두 기록을 보존하고 TAG를 바꾸세요.")
    rows=saved if len(saved)>=len(recent) else recent
    if rows:commit_rows(local,rows)
    return rows

def validate_options(methods,suite,repeats,tag,profile,k,min_gap,min_score):
    if isinstance(methods,str):methods=[methods]
    methods=list(methods)
    if not methods or any(x not in FOLDERS for x in methods) or len(set(methods))!=len(methods):
        raise ValueError("METHODS에서 M1~M5, M5-v2 중 중복 없이 한 개 이상 선택하세요.")
    if suite not in ("smoke","v2","new80","v3"):raise ValueError("SUITE를 확인하세요.")
    if repeats is None:repeats=5 if suite=="v3" else 1
    if type(repeats)!=int or repeats<1:raise ValueError("REPEATS는 양의 정수 또는 None입니다.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",tag):raise ValueError("TAG에는 영문, 숫자, -, _만 쓰세요.")
    if "M5-v2" in methods and (min_gap is not None or min_score is not None):raise ValueError("재질문 조건에서는 점수 임계값을 사용하지 않습니다.")
    if profile!="schema":raise ValueError("비교 조건은 M3-C의 schema로 고정합니다.")
    if type(k)!=int or not 1<=k<=5:raise ValueError("TOP_K는 1~5 사이 정수입니다.")
    for x in (min_gap,min_score):
        if x is not None and (type(x) not in (float,int) or not math.isfinite(x)):
            raise ValueError("임계값은 유한한 숫자 또는 None입니다.")
    return methods,repeats

def run_batch(methods,suite="smoke",repeats=None,tag="base",profile="schema",slm_device="cuda",
              e5_device="auto",k=5,min_gap=None,min_score=None,save="auto",work="/content/DriveScript_Colab"):
    methods,repeats=validate_options(methods,suite,repeats,tag,profile,k,min_gap,min_score)
    gpu=provision(methods,slm_device,e5_device)
    work,root=project_paths(save,work)
    preflight(work)
    cases=get_cases(suite)
    count=len(cases)*repeats
    options=SimpleNamespace(k=k,min_gap=min_gap,min_score=min_score)
    run_id=f"QwenC_{RUNNER_ID}_{suite}_{repeats}x_k{k}_{slm_device}_{e5_device}_{tag}"
    print(f"{run_id} · {len(cases)}문항 × {repeats}회 × {len(methods)}조건")
    protocol=dict(dataset=suite,num_cases=len(cases),runner=RUNNER_ID,state_view="seven_functions",prompt_sha=C_PROMPT_SHA,sha256=fingerprint(encode(cases).encode()),repeats=repeats,
                  k=k,min_gap=min_gap,min_score=min_score,profile=profile,commit=COMMIT,
                  code=VERSION,inputs=CHECKSUMS,slm_device=slm_device,e5_device=e5_device)
    def folder(m):return root/FOLDERS[m]/"results"/run_id
    for m in FOLDERS:
        conf=folder(m)/"config.json"
        if conf.exists() and read_json(conf).get("protocol")!=protocol:
            raise ValueError(f"{m} 기존 설정과 다릅니다. 새 TAG를 사용하세요.")
    e5=info=port=engine=None
    def call(text,snap,allowed):
        return generate(port,text,snap,allowed)
    archive=None
    try:
        with ExitStack() as stack:
            for mode in methods:
                p=folder(mode)
                p.mkdir(parents=True,exist_ok=True)
                file=p/"cases.json"
                config=p/"config.json"
                if (not config.exists() and has_log(file)) or (not has_log(file) and (p/"summary.csv").exists()):
                    raise ValueError(f"{mode} 결과 파일 구성이 올바르지 않습니다. 새 TAG로 실행하세요.")
                # Drive에는 10건 단위 스냅샷을 남기고, 활성 런타임의 저널은 문항별로 갱신한다.
                key=fingerprint(encode([str(root),protocol]).encode())[:20]
                local=file if root==work/"output" else work/"journal"/key/run_id/mode/"cases.json"
                if local!=file and not config.exists() and has_log(local):
                    raise ValueError("현재 연결된 Drive에서 이전 설정을 찾을 수 없습니다. 새 TAG를 사용하세요.")
                rows=recovery(file,local,mode,cases,repeats)
                start_pos=len(rows)
                print(f"\n{mode} · 기존 {start_pos}/{count}건",flush=True)
                needs_check=mode in ("M4","M5","M5-v2") and suite=="v2" and not (p/"ambiguity_checks.json").exists()
                if start_pos==count and not needs_check:
                    commit_rows(file,rows)
                    report(mode,rows,cases,repeats,p)
                    errors_csv(p,rows)
                    continue
                need_e5=mode in E5_METHODS
                need_slm=mode in GEN_METHODS
                tfidf=TFIDF(bench.CATALOG,"stdlib") if mode=="M1" else None
                if need_e5 and e5 is None:
                    e5,info=prepare_e5(work,e5_device,gpu)
                if need_slm and port is None:
                    port,engine=stack.enter_context(qwen_server(work,slm_device,gpu))
                uses_gpu=(need_slm and slm_device=="cuda") or (need_e5 and info["provider"]=="CUDAExecutionProvider")
                cfg=dict(method=mode,protocol=protocol,host=cpu_profile(),tfidf_backend=tfidf.backend if tfidf else None,
                         e5=info if need_e5 else None,model=ALIAS if need_slm else None,
                         gguf=dict(repo=MODEL_REPO,file=MODEL_FILE,sha256=MODEL_SHA) if need_slm else None,
                         prompt=PLAN_PROMPT if need_slm else None,generation=DEFAULTS if need_slm else None,
                         engine=engine if need_slm else None,
                         llama_cpp=BUILD if need_slm else None,slm_device=slm_device if need_slm else None,
                         gpu=gpu if uses_gpu else None,python=platform.python_version(),arch=platform.machine())
                if config.exists() and read_json(config)!=cfg:
                    raise ValueError(f"{mode} 실행 장치 또는 버전이 달라졌습니다. 같은 환경으로 재개하거나 TAG를 변경하세요.")
                if not config.exists():save_json(config,cfg)
                if need_slm:
                    _,warm=call("음악 볼륨을 11로 설정해 줘.",server.Vehicle().snapshot(),IDS)
                    print("예열 완료 · 집계 제외 ·",warm["finish"],warm["raw"][:150],flush=True)
                search=tfidf.search if tfidf else e5.search if need_e5 else None
                t0=time.perf_counter()
                invalid=0
                try:
                    for pos in range(start_pos,count):
                        cycle,index=divmod(pos,len(cases))
                        row=evaluate(cases[index],mode,cycle+1,search,call,options)
                        append_row(local,pos,row)
                        rows.append(row)
                        if local!=file and len(rows)%10==0:save_json(file,rows)
                        if row["route"]=="slm":
                            invalid=invalid+1 if row["trace"].get("invalid_json_or_truncated") else 0
                            if invalid==3:print("경고 · 연속 3회 JSON 오류 또는 토큰 한도 도달. 원문과 PROFILE을 확인하세요.")
                        if suite=="smoke" or len(rows)%10==0 or pos==start_pos or len(rows)==count or (slm_device=="cpu" and row["route"]=="slm"):
                            eta=(time.perf_counter()-t0)*(count-len(rows))/(len(rows)-start_pos)
                            print(f"{mode} {len(rows):>3}/{count} · {row['id']} {row['route']} {row['status']} "
                                  f"· {row['ms']:.1f} ms · 이 조건 약 {eta/60:.1f}분 남음",flush=True)
                finally:
                    if rows:
                        commit_rows(local,rows)
                        if local!=file:save_json(file,rows)
                        report(mode,rows,cases,repeats,p)
                        errors_csv(p,rows)
                if needs_check:
                    save_json(p/"ambiguity_checks.json",do_checks(mode,search,call,options))
                archive=export_run(root,run_id,protocol)
    finally:
        if any((folder(m)/"cases.json").is_file() for m in methods):
            archive=export_run(root,run_id,protocol)
            print("\n결과 ZIP",archive,flush=True)
    return dict(root=root,run_id=run_id,archive=archive,comparison=root/"comparison"/run_id/"summary.csv")



def main():
    import argparse
    p=argparse.ArgumentParser(description="DriveScript · Qwen2.5-1.5B-Instruct Q4_K_M")
    p.add_argument("methods",nargs="*",metavar="M1..M5",help="생략하면 M2, M5-v2, M5")
    p.add_argument("--suite",choices=["smoke","v2","new80","v3"],default="v2")
    p.add_argument("--repeats",type=int)
    p.add_argument("--tag",default="base")
    p.add_argument("--profile",choices=["schema"],default="schema")
    p.add_argument("--slm-device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--e5-device",choices=["auto","cpu","cuda"],default="auto")
    p.add_argument("--k",type=int,default=5)
    p.add_argument("--min-score",type=float)
    p.add_argument("--min-gap",type=float)
    p.add_argument("--save",choices=["auto","local","drive"],default="auto")
    p.add_argument("--work",default="/content/DriveScript_Colab" if Path("/content").is_dir() else "DriveScript_Colab")
    opts=vars(p.parse_args())
    opts["methods"]=[("M5-v2" if m.upper()=="M5-V2" else m.upper()) for m in opts["methods"]] or ["M2","M5-v2","M5"]
    present(run_batch(**opts))

if __name__=="__main__":
    main()
