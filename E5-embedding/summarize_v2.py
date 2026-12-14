"""Render the GitHub presentation evidence from saved benchmark traces."""
import argparse
from pathlib import Path
import hashlib
import json
import statistics


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def timing(rows):
    return f"{statistics.median(row['ms'] for row in rows):,.1f}" if rows else "—"


def outcome(row):
    if row is None:
        return "미측정"
    if row["correct"]:
        return "성공"
    return {"clarify": "재질문", "blocked": "검증 차단"}.get(row["status"], "상태 불일치")


def render(version="v2"):
    data_file = f"eval_text_{version}.json"
    cases = read(data_file)["cases"]
    expected_ids = {case["id"] for case in cases}
    reports = [read(f"results_{version}_{method}.json") for method in ("local", "gpt")]
    sha = hashlib.sha256((ROOT / data_file).read_bytes()).hexdigest()
    if any(report["dataset_sha256"] != sha for report in reports) or reports[0]["candidate_ids"] != reports[1]["candidate_ids"]:
        raise ValueError("Dataset or capability set differs across runs.")
    groups = []
    for report in reports:
        first = {row["id"]: row for row in report["rows"] if row["repeat"] == 1}
        if set(first) - expected_ids:
            raise ValueError("Unexpected case ID.")
        groups.append(first)
    local, remote = groups
    all_local, all_remote = (r["rows"] for r in reports)
    correct = [sum(row["correct"] for row in first.values()) for first in groups]
    names = ["E5-small + 규칙", reports[1]["model"]]
    lines = [f"# 차량 명령 {len(cases)}문항 실행 정확도와 응답 시간", "",
             "한국어 텍스트로 요청한 상태 변화가 가상 차량에 정확히 반영되는지 비교했다. 블루투스 등록·삭제, 미디어 음량, 후석 취침, 에어컨, 운전석·조수석 온도의 7개 기능을 대상으로 했다.", "",
             "## 결과 요약", "",
             "| 방식 | 첫 회 성공 문항 | 첫 회 정확도 | 전체 반복 성공/측정 | 응답 시간 중앙값 |",
             "|---|---:|---:|---:|---:|"]
    for name, n, first, rows in zip(names, correct, groups, [all_local, all_remote]):
        accuracy = f"{100*n/len(cases):.0f}%" if len(first) == len(cases) else "진행 중"
        lines.append(f"| {name} | {n}/{len(first)} | {accuracy} | {sum(row['correct'] for row in rows)}/{len(rows)} | {timing(rows)} ms |")
    if len(remote) == len(cases):
        remote_only = [i for i in local if remote[i]["correct"] and not local[i]["correct"]]
        local_only = [i for i in local if local[i]["correct"] and not remote[i]["correct"]]
        paired_counts = (f"첫 회에 GPT만 성공한 문항은 {len(remote_only)}개, 로컬만 성공한 문항은 {len(local_only)}개였다."
                         if version == "v3" else
                         f"GPT만 성공한 문항은 {len(remote_only)}개({', '.join(remote_only) or '해당 없음'}), "
                         f"로컬만 성공한 문항은 {len(local_only)}개({', '.join(local_only) or '해당 없음'})였다.")
        lines.extend(["", paired_counts + " "
                      f"이 PC에서 관측한 중앙 응답 시간은 로컬 {timing(all_local)} ms, GPT {statistics.median(r['ms'] for r in all_remote)/1000:.2f}초였다."])
    else:
        shared = set(remote) & set(local)
        paired_local = sum(local[i]["correct"] for i in shared)
        paired_remote = sum(remote[i]["correct"] for i in shared)
        lines.extend(["", f"**중간 결과** · 두 방식 모두 응답이 있는 {len(shared)}개 문항에서 로컬은 {paired_local}/{len(shared)}, "
                      f"GPT는 {paired_remote}/{len(shared)}를 성공했다. GPT 미측정 문항은 "
                      + ", ".join(c["id"] for c in cases if c["id"] not in remote) + "이다."])
    if reports[1].get("service_events"):
        lines.extend(["", "API 서비스 기록 · " + " ".join(reports[1]["service_events"]) + " 서비스 오류와 대기 시간은 정상 응답 시간 통계에서 제외했다."])
    lines.extend(["", "정확도는 문항별 첫 실행을 사용했다. 시간은 재질문·실패를 포함해 저장된 모든 호출의 중앙값이다. 두 방식 모두 문항당 5회 측정하도록 설정했다. 로컬 모델은 미리 예열했다.",
                  "", "## 과제별 결과", "",
                  "| 과제 | E5-small + 규칙 | GPT |", "|---|---:|---:|"])
    for task in dict.fromkeys(c["task"] for c in cases):
        cells = []
        for group in groups:
            rows = [r for r in group.values() if r["task"] == task]
            cells.append(f"{sum(r['correct'] for r in rows)}/{len(rows)}" if rows else "—")
        lines.append(f"| {task} | {' | '.join(cells)} |")
    if version == "v3":
        old = {c["id"]: c for c in read("eval_text_v2.json")["cases"]}
        if not set(old) <= expected_ids or any(c != old[c["id"]] for c in cases if c["id"] in old):
            raise ValueError("Retained v2 cases differ.")
        lines.extend(["", "### 기존 문항과 신규 문항", "",
                      "| 문항 집합 | 로컬 첫 회 | GPT 첫 회 | 로컬 5회 누적 | GPT 5회 누적 |",
                      "|---|---:|---:|---:|---:|"])
        for label, ids in [("v2에서 유지한 20개", set(old)), ("v3에서 추가한 80개", expected_ids - set(old))]:
            cells = []
            for rows in [local.values(), remote.values(), all_local, all_remote]:
                matching = [r for r in rows if r["id"] in ids]
                cells.append(f"{sum(r['correct'] for r in matching)}/{len(matching)}")
            lines.append(f"| {label} | {' | '.join(cells)} |")
        lines.extend(["", "### 반복 측정의 일관성", "",
                      "같은 발화를 다섯 번 입력했을 때 실행 후 상태가 정답과 일치한 횟수를 집계했다.", "",
                      "| 방식 | 5회 모두 성공 | 1~4회 성공 | 5회 모두 실패 |", "|---|---:|---:|---:|"])
        for name, rows in zip(names, [all_local, all_remote]):
            attempts = {i: [] for i in expected_ids}
            for row in rows:
                attempts[row["id"]].append(row)
            counts = [sum(r["correct"] for r in batch) for batch in attempts.values()
                      if sorted(r["repeat"] for r in batch) == [1, 2, 3, 4, 5]]
            lines.append(f"| {name} | {counts.count(5)} | {sum(0 < n < 5 for n in counts)} | {counts.count(0)} |")
        successful_pairs = ({(r["id"], r["repeat"]) for r in all_local if r["correct"]} &
                            {(r["id"], r["repeat"]) for r in all_remote if r["correct"]})
        if successful_pairs:
            paired_times = [timing([r for r in rows if (r["id"], r["repeat"]) in successful_pairs])
                            for rows in (all_local, all_remote)]
            lines.extend(["", f"같은 문항·회차에서 두 방식이 모두 성공한 {len(successful_pairs)}쌍의 중앙 응답 시간은 "
                          f"로컬 {paired_times[0]} ms, GPT {paired_times[1]} ms였다."])
        misses = [r for r in local.values() if not r["correct"]]
        clarifications = sum(r["status"] == "clarify" for r in misses)
        lines.extend(["", "### 로컬 실패 사례", "",
                      f"첫 회 실패 {len(misses)}건 중 {clarifications}건에서 로컬 시스템이 재질문했다. "
                      "기능 검색, 인자 결정, 상태 보존이 최종 점수에 함께 반영된다."])
        deletion = local["1-12"]
        if deletion["actions"] == [{"id": "bluetooth.forget", "args": {"device_ids": ["BT01"]}}]:
            lines.extend(["", "- **1-12 · 삭제 대상 선택**　“갤럭시 S23은 남겨 두고, 예전에 쓰던 갤럭시 S10만 목록에서 지워.” "
                          "삭제 기능을 선택했지만 보존해야 할 S23(BT01)을 삭제했다. 정답은 S10(BT02) 삭제였다."])
        sleep = local["3-9"]
        if sleep["status"] == "clarify" and sleep["trace"][0]["selected"] == "audio.rear_sleep":
            lines.extend(["- **3-9 · 기존 상태 보존**　“후석 취침 설정 해제해 줘. 재생 중인 노래는 그대로 두고.” "
                          "첫 절에서 후석 취침 기능을 선택했지만 재생 상태를 유지하라는 둘째 절에서 재질문해 전체 요청을 실행하지 못했다."])
    lines.extend(["", "## 문항별 비교", "",
                  "시간 단위는 ms다. 각 시간 열은 해당 문항에서 수집한 반복 호출의 중앙값이고 판정은 첫 회 기준이다. ‘상태 불일치’에는 복합 명령의 일부만 수행한 경우도 포함한다.", "",
                  "| ID | 입력 문장 | 로컬 판정 | 로컬 시간 | GPT 판정 | GPT 시간 | GPT 반복 성공/측정 |",
                  "|---|---|---|---:|---|---:|---:|"])
    for case in cases:
        i = case["id"]
        reps = [r for r in all_remote if r["id"] == i]
        lines.append(f"| {i} | {case['text']} | {outcome(local[i])} | {timing([r for r in all_local if r['id'] == i])} | {outcome(remote.get(i))} | {timing(reps)} | {sum(r['correct'] for r in reps)}/{len(reps)} |")
    lines.extend(["", "## 실패 문항에서 관찰된 동작", "",
                  "| 방식 | 문항 | 관찰된 실행 또는 재질문 |", "|---|---|---|"])
    for name, group in zip(names, groups):
        for i, row in group.items():
            if not row["correct"]:
                actions = ", ".join(a["id"] + " " + json.dumps(a["args"], ensure_ascii=False) for a in row["actions"])
                detail = row["reason"] or actions or row["status"]
                lines.append(f"| {name} | {i} | {detail.replace('|', '/').replace(chr(10), ' ')} |")
    versions = sorted({r["trace"]["model_version"] for r in all_remote if r["trace"].get("model_version")})
    usage = [r["trace"]["usage"] for r in all_remote if r["trace"].get("usage")]
    if usage:
        lines.extend(["", "## GPT 토큰 사용량", "",
                      f"사용량이 반환된 {len(usage)}회 기준 입력 {sum(x['input_tokens'] for x in usage):,}토큰, "
                      f"출력 {sum(x['output_tokens'] for x in usage):,}토큰이다. "
                      f"입력 중 캐시 적중은 {sum((x.get('input_tokens_details') or {}).get('cached_tokens', 0) for x in usage):,}토큰이다."])
        if version == "v2" and reports[1]["model"] == "gpt-6.2-sol":
            cost = 0.0
            for sample in usage:
                detail = sample.get("input_tokens_details") or {}
                cached = detail.get("cached_tokens", 0)
                written = detail.get("cache_write_tokens", 0)
                long_write = (detail.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0)
                cost += (sample["input_tokens"] - cached - written) * 2 + cached * 0.1
                cost += (written - long_write) * 2.5 + long_write * 5 + sample["output_tokens"] * 10
            lines.extend(["", f"표준 단가와 응답의 토큰 내역으로 계산한 {len(usage)}건의 예상 비용은 **US${cost/1_000_000:.3f}**다. "
                          "실제 차감액은 계정 결제 내역에서 확인한다. [OpenAI 모델별 가격](https://developers.openai.com/api/docs/models/gpt-6.2-sol)"])
    lines.extend(["", "## 측정 조건과 해석 범위", "",
                  f"- GPT API 요청 ID는 `{reports[1]['model']}`이며, 저장된 응답의 `model`은 {', '.join(versions)}였다. 입력 데이터는 가상의 차량 상태와 한국어 텍스트다.",
                  "- 각 호출마다 확장 모드 초기 상태를 복제하고 문항의 초기 조건을 적용했다. 정답은 실행을 마친 뒤 채점기에만 제공했다.",
                  "- 로컬은 절마다 7개 중 상위 5개를 검색한 다음 규칙으로 인자를 채웠다. GPT에는 한 요청에 7개 기능 규격, 차량 상태, 명령 원문을 제공했다. 숫자가 생략된 음량 변화량은 두 방식 모두 ±3이다.",
                  "- 성공은 실행 확정 후의 차량 상태가 기대 상태와 일치한 경우다. 블루투스는 등록 이름과 기존 기기 보존까지 검사한다. 내부 revision과 새 기기에 할당된 임의 ID는 비교에서 제외한다.",
                  "- 시간은 벤치마크에서 입력 처리 시작부터 Dry Run 응답까지 측정했다. GPT에는 API 왕복이 포함된다. 브라우저 표시, 사용자 확인, 실행 확정, 사후 채점은 제외했다.",
                  f"- 로컬 측정 PC는 Windows, Intel Core i5-1155G7, Python 3.11.9, ONNX Runtime 1.23.2 CPU였다. 최초 로딩·예열은 {reports[0]['warmup_ms']/1000:.2f}초였다.",
                  ("- 고정된 100문항 중 20개는 v2에서도 평가했고 80개는 새로 작성했다. 반복 횟수는 새로운 발화 수에 포함하지 않는다. "
                   "sLLM 단독 및 임베딩 + sLLM의 성능은 이번 실험에서 측정하지 않았다."
                   if version == "v3" else "- 이 결과는 고정된 20문항에 한정된다. 12문항은 개발 당시 사용한 문장이고 8문항은 교체했다. sLLM 단독 및 임베딩 + sLLM은 이 표의 측정 대상에서 제외했다."),
                  "", "## 코드와 근거 파일", "",
                  "| 파일 | 역할 |", "|---|---|",
                  f"| [{data_file}]({data_file}) | 고정된 입력, 초기 상태 보정, 기대 결과 |",
                  "| [capabilities_expanded.json](capabilities_expanded.json) · [initial_state_expanded.json](initial_state_expanded.json) | 기능 규격과 기본 상태 |",
                  "| [embedding_search.py](embedding_search.py) · [rule_planner.py](rule_planner.py) | 임베딩 검색과 규칙 기반 실행 계획 |",
                  "| [server.py](server.py) | 가상 차량, Dry Run, 실행 후 상태 변화 |",
                  "| [benchmark_v2.py](benchmark_v2.py) | GPT 프롬프트와 API 호출, 공통 채점, 시간 측정 |",
                  f"| [로컬 원자료](results_{version}_local.json) · [GPT 원자료](results_{version}_gpt.json) | 호출별 판정, 시간, 해석한 동작과 실제 상태 변화 |",
                  "| [summarize_v2.py](summarize_v2.py) | 원자료를 읽어 이 표를 재생성 |",
                  "", "## 재현 방법", "",
                  "프로젝트 폴더에서 PowerShell로 실행한다. 첫 설치는 [모델 설치 스크립트](setup_embedding.ps1)를 사용한다. GPT 실행은 OpenAI API 키를 사용자 환경변수에 등록한 뒤 진행한다. API 호출 없이 표만 갱신하려면 마지막 줄만 실행한다.", "",
                  "```powershell",
                  f"& \"$env:LOCALAPPDATA/DriveScript/embedding-venv/Scripts/python.exe\" benchmark_v2.py local --dataset {version} --repeats 5",
                  "$env:OPENAI_API_KEY = [Environment]::GetEnvironmentVariable('OPENAI_API_KEY', 'User')",
                  f"python benchmark_v2.py gpt --dataset {version} --model {reports[1]['model']} --repeats 5 --resume",
                  f"python summarize_v2.py --dataset {version}", "```", "",
                  f"데이터셋 SHA-256 · `{sha}`", ""])
    path = ROOT / ("Embedding_test_v3.md" if version == "v3" else "Embedding_test.md")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--dataset", choices=["v2", "v3"], default="v2")
    render(cli.parse_args().dataset)
