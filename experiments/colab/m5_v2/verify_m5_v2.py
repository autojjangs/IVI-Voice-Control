"""Verify saved DriveScript ZIPs using the recorded E5 hits and Qwen responses.
Uses only Python 3.10+ and the sibling run_m5_v2.py, with no downloads.
"""
import argparse
import csv
import io
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import run_m5_v2 as run


def verify(ok, where):
    if not ok:
        raise ValueError(f"기록 검증 실패 · {where}")


def entry(archive, folder, name):
    paths=[p for p in archive.namelist() if p.startswith(folder+"/") and p.endswith("/"+name)]
    verify(len(paths)==1, (folder,name))
    return archive.read(paths[0])


def csv_data(archive, name):
    return list(csv.DictReader(io.StringIO(entry(archive,"comparison",name).decode("utf-8-sig"))))


def replay(case, data):
    method=data["method"]
    def search(q, top_k, candidate_ids):
        verify(top_k==5 and q in data["candidates"] and set(candidate_ids)==set(run.IDS),case['id'])
        return {"candidates":data["candidates"][q]}

    def recorded(text,snap,ids):
        verify(text==data["text"] and sorted(ids)==data["model_ids"],case["id"])
        trace=data["trace"]
        try:
            d=json.loads(trace["raw"])
        except ValueError:
            d=None
        invalid=not isinstance(d,dict) or trace["finish"]=="length"
        verify(invalid==bool(trace.get("invalid_json_or_truncated")),case["id"])
        return (None if invalid else d),trace

    options=SimpleNamespace(k=5,min_gap=None,min_score=None)
    return run.evaluate(case, method, data["repeat"],search,recorded,options)


def audit(file):
    with zipfile.ZipFile(file) as z:
        verify(not z.testzip(),"ZIP CRC")
        summary=csv_data(z,"summary.csv")
        records={}
        cfgs={}
        for metrics in summary:
            mode=metrics["method"]
            verify(mode in run.FOLDERS and mode not in records,mode)
            folder=run.FOLDERS[mode]
            cfg=json.loads(entry(z,folder,"config.json"))
            cfgs[mode]=cfg
            rows=json.loads(entry(z,folder,"cases.json"))
            proto=cfg["protocol"]
            verify(proto==next(iter(cfgs.values()))["protocol"], "protocol")
            verify(proto["runner"]==run.RUNNER_ID and cfg["method"]==mode,mode)
            verify(proto["dataset"] in ("v2","new80") and proto["k"]==5 and
                   proto["min_score"] is None and proto["min_gap"] is None,"dataset")
            cases=run.get_cases(proto["dataset"])
            verify(run.fingerprint(run.encode(cases).encode())==proto["sha256"],"case hash")
            verify(len(rows)==len(cases)*proto["repeats"],mode)
            if mode in run.E5_METHODS:
                expected="CUDAExecutionProvider" if proto["e5_device"]=="cuda" else "CPUExecutionProvider"
                verify(cfg["e5"]["provider"]==expected,mode+" E5")
            if mode in run.GEN_METHODS:
                verify(cfg["slm_device"]==proto["slm_device"] and cfg["gguf"]["sha256"]==run.MODEL_SHA
                       and cfg["generation"]==run.DEFAULTS and cfg["prompt"]==run.PLAN_PROMPT,mode+" Qwen")
                verify((cfg["engine"]["target"]=="cpu")== (proto["slm_device"]=="cpu"),mode+" engine")
            for i,row in enumerate(rows):
                case=cases[i%len(cases)]
                verify(row["repeat"]==1+i//len(cases) and row["method"]==mode and row["ms"]>=0,mode)
                for k in ("id","task","text"):
                    verify(row[k]==case[k],k)
                actual=replay(case,row)
                for k in ("status","executed","correct","actions","rule_status","route","triggers",
                          "extra_volume","missing_expected_ids","retrieved_ids"):
                    verify(actual[k]==row[k],(case["id"],mode,k))
            calculated=run.stats(mode,rows,len(cases),proto["repeats"])
            verify(all(str(v)==metrics[k] for k,v in calculated.items()),mode+" summary")
            records[mode]=rows
        verify(bool(records),"no results")
        if proto["dataset"]=="new80" and proto["slm_device"]=="cpu" and "M5" not in records:
            verify(set(records)=={"M1","M2","M5-v2"},"complete CPU methods")
            verify(cfgs["M2"]["e5"]==cfgs["M5-v2"]["e5"],"CPU E5 configs")
        elif proto["dataset"]=="new80":
            verify(set(records)=={"M1","M2","M5","M5-v2"},"new80 methods")
            verify(cfgs["M5"]["engine"]==cfgs["M5-v2"]["engine"],"engine")
            verify(cfgs["M5"]["e5"]==cfgs["M5-v2"]["e5"]==cfgs["M2"]["e5"],"E5 configs")
        if "M5-v2" in records:
            pairs=run.match_methods({m:{(r["id"],r["repeat"]):r for r in rr} for m,rr in records.items()})
            verify([{k:str(v) for k,v in r.items()} for r in pairs]==csv_data(z,"policy_pairs.csv"),"pairs")
        print(file.name,"OK",proto["dataset"],proto["slm_device"])
        for m,rows in records.items():
            print(m,len(rows),dict(Counter(r['status'] for r in rows)), "Qwen",sum(r['route']=='slm' for r in rows))
        return records


def run_all(files):
    with tempfile.TemporaryDirectory() as temp:
        run.preflight(Path(temp))
        return [audit(Path(f)) for f in files]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip",nargs="+",type=Path)
    run_all(parser.parse_args().zip)
