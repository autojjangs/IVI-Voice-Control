"""Score v2 against independent simulator instances. python benchmark_v2.py local"""
import argparse
import copy
import hashlib
import json
import os
import socket
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

os.environ["DRIVESCRIPT_VEHICLE_MODE"] = "expanded"
import server
from rule_planner import TASK_IDS, interpret
from embedding_search import MODEL_ID, REVISION

ROOT = Path(__file__).resolve().parent
CATALOG = [{k: e[k] for k in ("id", "name", "description", "parameters", "goals")}
           for e in server.CAT["capabilities"] if e["id"] in TASK_IDS]


def grade(before, after, expected):
    goal = copy.deepcopy(before)
    for path, value in expected.get("set", {}).items():
        server.setpath(goal, path, value)
    old = {d["id"] for d in before["bluetooth"]["devices"]}
    added = [d for d in after["bluetooth"]["devices"] if d["id"] not in old]
    names = expected.get("add_device_names", [])
    if Counter(d["name"] for d in added) != Counter(names):
        return False
    removed = expected.get("remove_device_ids", [])
    goal["bluetooth"]["devices"] = [d for d in goal["bluetooth"]["devices"] if d["id"] not in removed]
    for d in added:
        goal["bluetooth"]["devices"].append(dict(id=d["id"], name=d["name"], phone=False,
                                                 audio=False, last_seen_days=None))
    return not server.diff(goal, after)


def remote_plan(text, snap, model, key, provider):
    instructions = (
        '가상 차량 명령을 해석한다. 아래 기능 ID와 인자 규격만 사용한다. JSON 객체 한 개로 응답한다. '
        '출력은 {"decision":"plan","plan":{"actions":[{"id":"기능ID","args":{}}],'
        '"intent_type":"configuration 또는 operation","expected_revision":현재revision}} '
        '또는 {"decision":"clarify","message":"질문"} 이다. '
        '복합 요청은 하나의 계획에 담고 언급하지 않은 설정과 기존 기기는 보존한다. '
        '변화량을 생략한 음량 올림/내림은 ±3이다. SYNC가 켜지면 한 좌석 온도 설정이 양쪽에 반영된다. '
        '마지막 연결 이후 경과일은 last_seen_days이다. 등록 시 발화의 기기 이름을 사용한다.'
    )
    payload = json.dumps(dict(functions=CATALOG, snapshot=snap, text=text), ensure_ascii=False)
    if provider == "gpt":
        body = {"model": model, "instructions": instructions, "input": "JSON 실행 계획을 작성하세요.\n" + payload, "store": False,
                "text": {"format": {"type": "json_object"}}, "max_output_tokens": 2048}
        url = "https://api.openai.com/v1/responses"
        auth = {"Authorization": "Bearer " + key}
    else:
        body = {"systemInstruction": {"parts": [{"text": instructions}]},
                "contents": [{"parts": [{"text": payload}]}],
                "generationConfig": {"responseMimeType": "application/json"}}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        auth = {"x-goog-api-key": key}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={**auth, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        reply = json.load(resp)
    if provider == "gpt":
        raw = "".join(p["text"] for item in reply.get("output", []) if item.get("type") == "message"
                      for p in item.get("content", []) if p.get("type") == "output_text")
        trace = {"model_version": reply.get("model"), "usage": reply.get("usage"), "raw": raw}
    else:
        parts = reply.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        raw = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        trace = {"model_version": reply.get("modelVersion"), "raw": raw}
    try:
        decision = json.loads(raw)
    except ValueError:
        decision = None
    return decision, trace


def run(args):
    data_path = ROOT / f"eval_text_{args.dataset}.json"
    dataset = json.loads(data_path.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    if args.method == "gpt":
        key = os.getenv("OPENAI_API_KEY")
    else:
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    local = args.method == "local"
    if not local and not key:
        raise SystemExit("Missing API key for " + args.method)
    model = MODEL_ID if local else args.model or {"gemini": "gemini-3.8-flash", "gpt": "gpt-6.2-sol"}[args.method]
    report = {"dataset": dataset["version"], "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
              "method": args.method, "model": model, "candidate_ids": sorted(TASK_IDS),
              "repeats": args.repeats, "timing": "in-process request preparation through dry run, before commit",
              "rows": []}
    if local:
        warm = time.perf_counter()
        server.SEARCH.search("차량 설정", 5, TASK_IDS)
        report.update(model_revision=REVISION, warmup_ms=1000 * (time.perf_counter() - warm))
    path = ROOT / f"results_{args.dataset}_{args.method}.json"
    if args.resume and path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        for field in ("dataset_sha256", "method", "model", "candidate_ids", "repeats"):
            if report[field] != previous[field]:
                raise SystemExit("Cannot resume: mismatch in " + field)
        report = previous
    finished = {(row["repeat"], row["id"]) for row in report["rows"]}
    for repeat in range(1, args.repeats + 1):
        for case in cases:
            if (repeat, case["id"]) in finished:
                continue
            v = server.Vehicle()
            for k, value in case["initial_overrides"].items():
                server.setpath(v.state, k, value)
            before = copy.deepcopy(v.state)
            start = time.perf_counter()
            snap = v.snapshot()
            if local:
                out = interpret(case["text"], snap, server.SEARCH.search, scope="tasks")
                decision, trace = out["decision"], out["steps"]
            else:
                for attempt in range(4):
                    try:
                        decision, trace = remote_plan(case["text"], snap, model, key, args.method)
                        break
                    except (urllib.error.HTTPError, TimeoutError, socket.timeout) as error:
                        code = getattr(error, "code", "timeout")
                        if code not in (500, 502, 503, 504, "timeout") or attempt == 3:
                            detail = error.read().decode(errors="replace").replace(key, "[redacted]") if hasattr(error, "read") else str(error)
                            raise SystemExit(f"{args.method} {code} at {case['id']}: {detail[:2000]}")
                        report.setdefault("retries", []).append({"id": case["id"], "repeat": repeat, "error": code})
                        time.sleep(10 * (attempt + 1))
                        start = time.perf_counter()
                        snap = v.snapshot()
            actions = decision.get("plan", {}).get("actions") if isinstance(decision, dict) and isinstance(decision.get("plan"), dict) else None
            if isinstance(actions, list) and any(not isinstance(a, dict) or a.get("id") not in TASK_IDS for a in actions):
                preview = {"status": "blocked", "reason": "허용된 7개 기능 밖의 동작"}
            else:
                preview = v.decision(decision)
            millis = 1000 * (time.perf_counter() - start)
            executed = bool(preview.get("token")) and v.execute(preview["token"], True)["status"] == "executed"
            row = dict(id=case["id"], task=case["task"], repeat=repeat, ms=round(millis, 3),
                       correct=executed and grade(before, v.state, case["expected"]),
                       status=preview["status"], reason=preview.get("message") or preview.get("reason"),
                       actions=preview.get("resolved_actions", []), diff=server.diff(before, v.state), trace=trace)
            report["rows"].append(row)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)
    first = [r for r in report["rows"] if r["repeat"] == 1]
    for task in dict.fromkeys(r["task"] for r in first):
        group = [r for r in first if r["task"] == task]
        print(task, sum(r["correct"] for r in group), "/", len(group))
    print("median ms", statistics.median(r["ms"] for r in report["rows"]))
    for r in first:
        if not r["correct"]:
            print(r["id"], r["status"], r["reason"], r["actions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["local", "gpt", "gemini"])
    parser.add_argument("--model")
    parser.add_argument("--dataset", choices=["v2", "v3"], default="v2")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
