"""Shared resources for all five methods."""
import hashlib, json, math, statistics, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "E5-embedding"
FOLDERS = {"M1":"M1_TFIDF","M2":"M2_E5_Rules","M3":"M3_SLM","M4":"M4_E5_SLM","M5":"M5_Selective_Hybrid"}
if not (SOURCE / "benchmark_v2.py").is_file():
    raise SystemExit("저장소 루트에 experiments와 E5-embedding 폴더를 나란히 놓아 주세요.")
sys.path.insert(0, str(SOURCE))
import benchmark_v2 as bench
import rule_planner as planner
import embedding_search as embed
server = bench.server
IDS = planner.TASK_IDS
if len(IDS)!=7 or {f["id"] for f in bench.CATALOG}!=IDS:
    raise SystemExit("현재 7개 기능의 실험 명세를 확인하세요.")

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

