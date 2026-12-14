"""Run a single condition or a set of conditions with separate logs."""
import argparse
import copy
import csv
import json
import platform
import re
import time
from pathlib import Path
from common.core import (ROOT, SOURCE, FOLDERS, IDS, SMOKE, bench, server, embed, elapsed,
                         preview, summary, encode, fingerprint)
from common.storage import (append_row, commit_rows, has_log, load_rows, normalized_protocol,
                            run_lock, save_csv, save_json)
from M1_TFIDF.method import TFIDF
from M2_E5_Rules.method import TwoThreadE5, rule_preview
from M3_SLM.method import PROMPT, DEFAULTS, generate, http
from M4_E5_SLM.method import retrieve
from M5_Selective_Hybrid.method import triggers

def evaluate(case, mode, cycle, search, model_call, args):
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
    retrieved = mode in ("M4","M5")
    if retrieved:
        parts,allowed = retrieve(text,find,args.k)
    if mode in ("M1","M2","M5"):
        if mode=="M5":
            reasons=triggers(text,parts,cache,args)
        if not reasons:
            pre=rule_preview(v,text,snap,find)
            rule_status=pre["status"]
            if mode=="M5" and not pre.get("token"):
                reasons.append("rule_"+pre["status"])
    if mode in ("M3","M4") or reasons:
        route = "slm"
        decision,trace = model_call(text,snap,allowed)
        pre = preview(v,decision,allowed)
    ms = elapsed(start)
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
                missing_expected_ids=missing,trace=trace)


def data(args):
    if args.suite=="smoke":
        return SMOKE, fingerprint(encode(SMOKE).encode())
    path=SOURCE/("eval_text_"+args.suite+".json")
    raw=path.read_bytes()
    return json.loads(raw.decode("utf-8-sig"))["cases"],fingerprint(raw.replace(b"\r\n",b"\n"))

def source_hashes():
    items=[SOURCE/f for f in ("benchmark_v2.py","server.py","embedding_search.py","rule_planner.py",
                              "initial_state_expanded.json","capabilities_expanded.json")]
    items += [ROOT/"run.py",ROOT/"common/core.py"]+[ROOT/d/"method.py" for d in FOLDERS.values()]
    items.append(ROOT/"common/storage.py")
    return {f.relative_to(ROOT.parent).as_posix():fingerprint(f.read_bytes().replace(b"\r\n",b"\n")) for f in items}

def folder(m,run_id):
    return ROOT/FOLDERS[m]/"results"/run_id

def compare(run_id):
    """Aggregate only completed methods that share the same protocol. No model is loaded."""
    grouped={"summary.csv":[],"by_task.csv":[]}
    signature=None
    for m in FOLDERS:
        p=folder(m,run_id)
        if not all((p/f).is_file() for f in ["config.json",*grouped]):
            continue
        with (p/"summary.csv").open(encoding="utf-8-sig",newline="") as file:
            total=list(csv.DictReader(file))
        if len(total)!=1 or total[0]["complete"]!="True" or total[0]["method"]!=m:
            continue
        conf=json.loads((p/"config.json").read_text(encoding="utf8"))
        conf["protocol"]=normalized_protocol(conf["protocol"])
        if signature is not None and signature!=conf["protocol"]:
            raise SystemExit("조건별 설정이 달라 비교표를 합치지 않았습니다. --tag로 실험을 구분하세요.")
        signature=conf["protocol"]
        grouped["summary.csv"].extend(total)
        with (p/"by_task.csv").open(encoding="utf-8-sig",newline="") as file:
            grouped["by_task.csv"].extend(csv.DictReader(file))
    if grouped["summary.csv"]:
        path=ROOT/"comparison"/run_id
        path.mkdir(parents=True,exist_ok=True)
        for f,rows in grouped.items():
            if rows:save_csv(path/f,rows)
        print("비교표:", path/"summary.csv")

def report(mode, rows, cases, repeats, p):
    if not rows:return
    metrics=summary(mode,rows,len(cases),repeats)
    tasks=[]
    for task in dict.fromkeys(c["task"] for c in cases):
        subset=[r for r in rows if r["task"]==task]
        if subset:
            n=sum(c["task"]==task for c in cases)
            tasks.append(dict(task=task,**summary(mode,subset,n,repeats)))
    save_csv(p/"by_task.csv",tasks)
    save_csv(p/"summary.csv",[metrics])
    print(f"{mode} | {metrics['first_success']}/{metrics['first_n']} | p50 {metrics['median_ms']} ms"
          f" | SLM {metrics['slm_call_pct']}% | {p}",flush=True)

def run(args):
    run_id=f"{args.suite}_{args.repeats}x_{args.tag}"
    with run_lock(ROOT/"comparison",run_id):
        run_locked(args,run_id)

def run_locked(args,run_id):
    cases,sha=data(args)
    if args.compare_only:
        compare(run_id)
        return
    protocol=dict(dataset=args.suite,sha256=sha,repeats=args.repeats,sources=source_hashes(),
                  k=args.k,min_score=args.min_score,min_gap=args.min_gap)
    for mode in FOLDERS:
        cfg=folder(mode,run_id)/"config.json"
        if cfg.exists() and normalized_protocol(json.loads(cfg.read_text(encoding="utf8"))["protocol"])!=protocol:
            raise SystemExit(f"{run_id} 설정이 다릅니다. 새 --tag 이름을 지정하세요.")
    model=None
    e5=None
    def call(text,snap,allowed):
        return generate(args.port,model,text,snap,allowed)
    for mode in args.methods:
        p=folder(mode,run_id)
        file=p/"cases.json"
        cfg=p/"config.json"
        if not has_log(file) and (p/"summary.csv").exists():
            raise SystemExit(f"{mode}의 기존 요약표가 있습니다. 덮어쓰지 않도록 새 --tag를 지정하세요.")
        if has_log(file) and not cfg.exists():
            raise SystemExit("기존 원본 로그에 설정 파일이 없습니다. 새 --tag를 사용하세요.")
        rows=load_rows(file,mode,cases,args.repeats)
        done={(r["repeat"],r["id"]) for r in rows}
        if len(rows)!=len(done) or any(r["method"]!=mode for r in rows):
            raise SystemExit("로그의 조건 또는 반복 번호가 일치하지 않습니다.")
        use_e5=mode in ("M2","M4","M5")
        use_model=mode in ("M3","M4","M5")
        tfidf=TFIDF(bench.CATALOG,args.tfidf_backend) if mode=="M1" else None
        if use_e5 and e5 is None:
            try:
                e5=TwoThreadE5(server.CAT["capabilities"])
                e5.search("차량 설정",5,IDS)
            except (ImportError,OSError,KeyError) as err:
                raise SystemExit(f"먼저 E5-embedding/setup_embedding.ps1로 E5를 준비하세요. {err}") from err
        if use_model and model is None:
            entries=http(args.port,"models").get("data",[])
            if len(entries)!=1 or "exaone" not in entries[0]["id"].lower():
                raise SystemExit("start_exaone.cmd로 EXAONE 서버를 시작하세요.")
            model=entries[0]["id"]
        config=dict(method=mode,protocol=protocol,model=model if use_model else None,
                    generation=DEFAULTS if use_model else None,prompt=PROMPT if use_model else None,
                    e5_revision=embed.REVISION if use_e5 else None,e5_threads=2 if use_e5 else None,
                    tfidf_backend=tfidf.backend if tfidf else None,
                    python=platform.python_version(),platform=platform.machine(),processor=platform.processor())
        previous=json.loads(cfg.read_text(encoding="utf8")) if cfg.exists() else None
        if previous is not None:
            compatible=dict(previous, protocol=normalized_protocol(previous["protocol"]))
            if compatible!=config:
                raise SystemExit(f"{mode} 실행 환경이 다릅니다. 새 --tag를 지정하세요.")
        p.mkdir(parents=True,exist_ok=True)
        if previous!=config:
            if previous is not None and not (p/"config.legacy.json").exists():
                save_json(p/"config.legacy.json",previous)
            save_json(cfg,config)
        if done:
            print(f"{mode} 기존 기록 {len(done)}건 확인, 남은 측정 {len(cases)*args.repeats-len(done)}건",flush=True)
        initial_count=len(rows)
        pending=file.with_suffix(".journal").exists() or file.with_suffix(".tmp").exists()
        if use_model and len(done)<len(cases)*args.repeats:
            print("EXAONE 준비 중. 예열 호출은 집계에서 제외합니다.",flush=True)
            call("음악 볼륨을 11로 설정해 줘.",server.Vehicle().snapshot(),IDS)
        search=tfidf.search if tfidf else e5.search if use_e5 else None
        try:
            for cycle in range(1,args.repeats+1):
                for case in cases:
                    key=cycle,case["id"]
                    if key in done:continue
                    r=evaluate(case,mode,cycle,search,call,args)
                    append_row(file,len(rows),r)
                    rows.append(r)
                    done.add(key)
                    print(f"{mode} {cycle}/{args.repeats} {case['id']:<5} {r['route']:<4} "
                          f"{r['status']:<12} {r['ms']:>8.1f} ms",flush=True)
        finally:
            if pending or len(rows)>initial_count:
                commit_rows(file,rows)
            report(mode,rows,cases,args.repeats,p)
        compare(run_id)

def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("methods",nargs="*",type=str.upper,choices=[*FOLDERS,"ALL"])
    p.add_argument("--suite",choices=["smoke","v2","v3"],default="smoke")
    p.add_argument("--repeats",type=int)
    p.add_argument("--port",type=int,default=8091)
    p.add_argument("--tag",default="base")
    p.add_argument("--k",type=int,choices=range(1,6),default=5)
    p.add_argument("--min-gap",type=float)
    p.add_argument("--min-score",type=float)
    p.add_argument("--tfidf-backend",choices=["auto","sklearn","stdlib"],default="auto")
    p.add_argument("--compare-only",action="store_true")
    a=p.parse_args(argv)
    if a.repeats is None:a.repeats=5 if a.suite=="v3" else 1
    if a.repeats<1:p.error("반복 수를 1 이상으로 지정하세요.")
    if not a.methods and not a.compare_only:p.error("M1, M2, M3, M4, M5 또는 all을 지정하세요.")
    if a.methods==["ALL"]:a.methods=list(FOLDERS)
    elif "ALL" in a.methods or len(set(a.methods))!=len(a.methods):p.error("실험 조건을 확인하세요.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}",a.tag):p.error("태그는 영문, 숫자, _, - 만 가능합니다.")
    if not 1<=a.port<=65535:p.error("포트 번호 오류")
    if a.min_gap is not None and not 0<=a.min_gap<=2:p.error("min-gap 범위 0~2")
    if a.min_score is not None and not -1<=a.min_score<=1:p.error("min-score 범위 -1~1")
    return a

if __name__=="__main__":
    try:run(options())
    except KeyboardInterrupt:
        raise SystemExit("중단했습니다. 같은 명령으로 이어서 실행할 수 있습니다.")
