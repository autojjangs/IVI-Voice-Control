"""Recheck a v2 M4/M5 results ZIP using its recorded E5 hits and Qwen responses."""
import argparse
import csv
import io
import json
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import run_m4_m5 as runner


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_record(archive, prefix, file):
    paths = [p for p in archive.namelist() if p.startswith(prefix + "/") and p.endswith("/" + file)]
    check(len(paths) == 1, f"Expected one {prefix}/{file} entry.")
    return archive.read(paths[0])


def replay(case, method, record, options):
    def search(query, top_k, candidate_ids):
        check(query in record["candidates"] and top_k == 5 and set(candidate_ids) == set(runner.IDS),
              f"Missing E5 hits for {case['id']}")
        return {"candidates": record["candidates"][query]}

    def call(text, snapshot, allowed):
        check(method != "M2" and text == record["text"] and sorted(allowed) == record["model_ids"],
              f"Candidate mismatch for {case['id']}")
        trace = record["trace"]
        decision = None if trace.get("invalid_json_or_truncated") else json.loads(trace["raw"])
        return decision, trace

    return runner.evaluate(case, method, 1, search, call, options)


def audit(path):
    data = {}
    configs = []
    with ZipFile(path) as archive:
        for method in ("M4", "M5"):
            folder = runner.FOLDERS[method]
            cfg = json.loads(read_record(archive, folder, "config.json"))
            configs.append(cfg)
            data[method] = json.loads(read_record(archive, folder, "cases.json"))
            check(cfg["method"] == method and len(data[method]) == 20, "Expected 20 unique v2 cases per method.")
        content = read_record(archive, "comparison", "summary.csv").decode("utf-8-sig")
        summary = {r["method"]: r for r in csv.DictReader(io.StringIO(content))}
    check(all(configs[0][k] == configs[1][k] for k in ("protocol", "e5", "generation", "gpu", "prompt", "engine")),
          "Mismatch between M4 and M5 configurations.")
    protocol = configs[0]["protocol"]
    check(protocol["runner"] == runner.RUNNER_ID and protocol["dataset"] == "v2" and
          protocol["repeats"] == 1 and protocol["k"] == 5 and
          protocol["min_gap"] is None and protocol["min_score"] is None, "Use the original v2 pilot settings.")
    cases = runner.get_cases("v2")
    check(runner.fingerprint(runner.encode(cases).encode()) == protocol["sha256"], "Case set has changed.")
    options = SimpleNamespace(k=5, min_gap=None, min_score=None)
    for method, rows in data.items():
        stats = runner.stats(method, rows, 20, 1)
        check(all(str(value) == summary[method][key] for key, value in stats.items()),
              f"{method} summary differs from raw records.")
        print(method, stats["first_success"], "/ 20 | p50", stats["median_ms"], "ms | p95", stats["p95_ms"],
              "ms | missing required IDs", stats["first_missing_ids_n"])
    outcomes = Counter()
    changes = {"gain": [], "loss": [], "fallback": []}
    print("case    M4           M5           route   rules        clarify-only")
    for case, a, b in zip(cases, data["M4"], data["M5"]):
        cid = case["id"]
        check(a["retrieved_ids"] == b["retrieved_ids"], f"{cid} candidate mismatch")
        for record in (a, b):
            check(cid == record["id"] and case["text"] == record["text"] and record["repeat"] == 1, cid)
            out = replay(case, record["method"], record, options)
            for k in ("correct", "executed", "route", "status", "actions", "triggers", "extra_volume", "missing_expected_ids"):
                check(record[k] == out[k], f"{cid} replay mismatch on {k}")
        if b["route"] == "slm":
            check(a["trace"]["raw"] == b["trace"]["raw"], f"{cid} raw model outputs differ")
        rule = replay(case, "M2", a, options)
        if rule["correct"] != b["correct"]:
            changes["gain" if b["correct"] else "loss"].append(cid)
        # This alternative policy is purely retrospective, with no fresh latency measurement.
        candidate = rule
        if rule["status"] == "clarify":
            candidate = a
            changes["fallback"].append(cid)
        outcomes["rules"] += int(rule["correct"])
        outcomes["clarify-only"] += int(candidate["correct"])
        print(f"{cid:<7} {a['status']:<12} {b['status']:<12} {b['route']:<7} {rule['status']:<12} {candidate['status']}")
    print("Offline replay only (out of 20)", dict(outcomes))
    print("M5 vs rules | gained", changes["gain"], "| lost", changes["loss"])
    print("Clarify-only fallback IDs", changes["fallback"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Original v2 pilot ZIP")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        runner.preflight(Path(tmp))
        audit(args.results)
