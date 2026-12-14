"""Verify local CPU traces and regenerate a paired comparison, using Python 3.10+."""
import argparse
import csv
import json
import math
import statistics as stats
import tempfile
from pathlib import Path
from types import SimpleNamespace

import ryzen as bench
from ryzen import ds

HERE = Path(__file__).resolve().parent
SETTINGS = [(2, False), (4, False), (8, False), (8, True)]
LABELS = ['Colab CPU · 2스레드', 'Ryzen · 2스레드', 'Ryzen · 4스레드',
          'Ryzen · 8스레드', 'Ryzen · 8스레드 + 캐시', 'Colab T4']
COLS = ['id','task','text','source','model_ms','prompt_ms','generation_ms','prompt_tokens',
        'cached','output_tokens','status','correct','same_output_as_t4','request_sha']


def read(path):
    return json.loads(path.read_bytes())


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def require(ok, where):
    if not ok:
        raise ValueError(f"기록 불일치 · {where}")


def replay(case, ref, raw, finish, use_cache):
    hashes = []
    def search(q, top_k, candidate_ids):
        require(top_k == 5 and set(candidate_ids)==set(ds.IDS), case['id'])
        return {"candidates":ref["candidates"][q]}
    def call(text, snap, allowed):
        require(text == case["text"] and sorted(allowed) == ref["model_ids"], case['id'])
        payload = ds.pilot_body(text, snap, allowed, "C")
        payload['cache_prompt'] = use_cache
        hashes.append(ds.fingerprint(ds.encode(payload).encode()))
        try:
            decision = json.loads(raw)
        except ValueError:
            decision = None
        if finish == "length" or not isinstance(decision, dict):
            decision = None
        return decision, dict(raw=raw,finish=finish)
    row = ds.evaluate(case, "M5-v2", 1, search, call, SimpleNamespace(k=5,min_gap=None,min_score=None))
    require(len(hashes) == 1 and row["route"] == "slm",case["id"])
    return row, hashes[0]


def normalize(case, ref, data, label, cache=False, local=False):
    require(data["text"]==case["text"] and data["id"]==case["id"] and
            data["route"]=="slm" and data["task"]==case["task"], case["id"])
    if local:
        row = data.copy()
        require(row['same_candidates'] and row['t4_model_ms']==ref['trace']['model_ms'],case["id"])
    else:
        require(data['method']=='M5-v2' and data['model_ids']==ref['model_ids'],case['id'])
        tr = data['trace']
        tm = tr['timings']
        row = dict(data, model_ms=tr['model_ms'], prompt_ms=tm['prompt_ms'],
                   generation_ms=tm['predicted_ms'], prompt_tokens=tr['usage']['prompt_tokens'],
                   cached=tm['cache_n'], output_tokens=tr['usage']['completion_tokens'],
                   raw=tr['raw'], finish=tr['finish'])
    verified, request_sha = replay(case, ref if local else data, row['raw'], row['finish'], cache)
    for key in ('id','status','correct','actions','reason'):
        require(verified[key]==row[key], (label,case['id'],key))
    if local:
        require(request_sha == row['request_sha'],(label,case['id'],'request'))
    require(0 <= row['cached'] <= row['prompt_tokens'],case['id'])
    require(row['cached']==0 or cache,case['id'])
    for field in ('model_ms','prompt_ms','generation_ms','prompt_tokens','output_tokens'):
        require(row[field]>0 and math.isfinite(row[field]),(case['id'],field))
    row.update(source=label, request_sha=request_sha, same_output_as_t4=row['raw']==ref['trace']['raw'])
    return row


def load_inputs(root, archive, snapshot):
    pairs = bench.cases_and_refs(archive,'eight')
    ids = [case['id'] for case,_ in pairs]
    require(len(ids)==len(set(ids))==8,'8문항')
    reports = {label:{} for label in LABELS}
    meta = read(snapshot)
    cpu = {r['id']:r for r in meta['rows']}
    require(len(cpu)==len(meta['rows']) and set(cpu)<=set(ids) and len(cpu)>0,'Colab CPU')
    for case, ref in pairs:
        i=case['id']
        reports[LABELS[-1]][i]=normalize(case,ref,ref,LABELS[-1])
        if i in cpu:
            reports[LABELS[0]][i]=normalize(case,ref,cpu[i],LABELS[0])
    for (n,cache),label in zip(SETTINGS,LABELS[1:-1]):
        directory=root/(f'eight_{n}t'+('_cache' if cache else ''))
        config=read(directory/'config.json')
        rows=read(directory/'cases.json')
        require(config['model_sha']==ds.MODEL_SHA and config['prompt_sha']==ds.C_PROMPT_SHA
                and config['runner']==ds.RUNNER_ID and config['archive_sha']==ds.sha_file(archive)
                and config['test']==ids and config['generation']==dict(ds.DEFAULTS,cache_prompt=cache)
                and config['batch_threads']==config['threads']==n and config['device']=='cpu'
                and config['gpu_layers']==0 and '13171' in config['runtime'],label)
        require([r['id'] for r in rows]==ids and all(r['threads']==n for r in rows),label)
        for (case,ref),row in zip(pairs,rows):
            reports[label][case['id']]=normalize(case,ref,row,label,cache,True)
    for i in ids:
        require(len({reports[l][i]['request_sha'] for l in LABELS if i in reports[l] and l!=LABELS[4]})==1,(i,'request'))
        require(len({reports[l][i]['prompt_tokens'] for l in LABELS if i in reports[l] and l!=LABELS[4]})==1,(i,'tokens'))
    return ids, reports, meta


def summarize(label, rows, group):
    med=lambda key:stats.median(r[key] for r in rows)
    ts=[r["model_ms"] for r in rows]
    return dict(group=group,source=label,n=len(rows),median_s=round(stats.median(ts)/1000,5),
                mean_s=round(stats.mean(ts)/1000,5),min_s=round(min(ts)/1000,5),max_s=round(max(ts)/1000,5),
                median_prompt_s=round(med('prompt_ms')/1000,5),median_generation_s=round(med('generation_ms')/1000,5),
                median_cached_tokens=med('cached'),success=sum(r['correct'] for r in rows),
                same_output_as_t4=sum(r['same_output_as_t4'] for r in rows))


def main():
    if not __debug__:
        raise RuntimeError('검증을 위해 Python -O 옵션을 빼고 실행하세요.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'ryzen_results')
    p.add_argument('--archive',type=Path,default=next((x for x in (HERE/bench.T4,HERE/'results'/bench.T4) if x.is_file()), HERE/bench.T4))
    p.add_argument('--snapshot',type=Path,default=HERE/'ryzen_results'/'colab_cpu.json')
    p.add_argument('--out',type=Path,default=HERE/'ryzen_results')
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        ds.preflight(Path(work))
        ids,results,meta=load_inputs(a.root,a.archive,a.snapshot)
    common=[i for i in ids if i in results[LABELS[0]]]
    a.out.mkdir(exist_ok=True,parents=True)
    write_table(a.out/'latency.csv',COLS,[data[i] for i in ids for data in results.values() if i in data])
    summary=[]
    groups=[('공통 발화',common,LABELS)]
    if len(common)!=len(ids):groups.append(('전체 표본',ids,LABELS[1:]))
    for group,selection,labels in groups:
        for label in labels:
            rows=[results[label][i] for i in selection]
            summary.append(summarize(label,rows,group))
    write_table(a.out/'summary.csv',list(summary[0]),summary)
    for r in summary:
        print(r['group'],r['n'],r['source'],r['median_s'],r['median_prompt_s'],r['median_generation_s'],r['success'])
    full={r['source']:r for r in summary}
    matched={r['source']:r for r in summary if r['group']=='공통 발화'}
    cpu,two,four,eight,warm,t4=LABELS
    reduction=100*(1-full[warm]['median_s']/full[eight]['median_s'])
    factor=matched[cpu]['median_s']/matched[eight]['median_s']
    same=sum(results[warm][i]['raw']==results[eight][i]['raw'] for i in ids)
    changed=[i for i in ids if results[warm][i]['status']!=results[eight][i]['status']]
    print('Colab/local median ratio',factor,'cache reduction %',reduction,'same outputs',same,'status changed',changed)
    first=results[cpu][ids[0]]
    def overview(rows):
        return ['| 장치와 조건 | 호출 중앙값 | 범위 | 입력 처리 중앙값 | 출력 생성 중앙값 | 성공 |',
                '|---|---:|---:|---:|---:|---:|']+[
                f"| {l} | {r['median_s']:.2f}초 | {r['min_s']:.2f}~{r['max_s']:.2f}초 | {r['median_prompt_s']:.2f}초 | {r['median_generation_s']:.2f}초 | {r['success']}/{r['n']} |"
                for l,r in rows.items()]
    lines=['# DriveScript  ·  노트북에서 Qwen이 응답하기까지','',
        f"Ryzen 7 7735U의 기본 설정 중 8스레드에서 가장 빨랐다. 8개 발화의 호출 시간 중앙값은 {full[eight]['median_s']:.2f}초였다. 공통 프롬프트를 재사용한 별도 실험에서는 {full[warm]['median_s']:.2f}초로 {reduction:.1f}% 줄었다.",'',
        f"Colab CPU와 노트북의 공통 {len(common)}문항에서 중앙값은 각각 {matched[cpu]['median_s']:.2f}초와 {matched[eight]['median_s']:.2f}초였다. 두 중앙값의 비는 {factor:.2f}배다. 스레드 수를 2개로 맞춘 노트북의 중앙값은 {matched[two]['median_s']:.2f}초다.",'',
        f"## 동일한 {len(common)}개 발화에서 비교한 Qwen 호출 시간",'']+overview(matched)+['']
    if len(common)<len(ids):
        lines+=['## 노트북과 T4에서 측정한 8개 발화','']+overview({l:full[l] for l in LABELS[1:]})+['']
    lines+=['각 구간의 중앙값은 서로 다른 발화에서 나올 수 있다. 호출 시간은 요청 전송부터 응답 수신까지이며 입력 및 출력 시간 외에 서버 처리 비용도 포함한다.','',
         '## 43초가 걸린 명령','',f"> {first['text']}",'',
         f"Colab CPU에서 판단까지 {first['ms']/1000:.2f}초가 소요됐다. 그중 Qwen 호출이 {first['model_ms']/1000:.2f}초였다. 입력 {first['prompt_tokens']:,}토큰을 처리하는 데 {first['prompt_ms']/1000:.2f}초, 출력 {first['output_tokens']}토큰을 생성하는 데 {first['generation_ms']/1000:.2f}초가 걸렸다. 노트북 8스레드에서는 같은 명령의 Qwen 호출이 {results[eight][ids[0]]['model_ms']/1000:.2f}초였다.",'',
         '## 발화별 Qwen 호출 시간','', '| ID | 유형 | Colab CPU | 노트북 2T | 4T | 8T | 8T + 캐시 | T4 | 8T 판정 |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    status={'success':'성공','wrong_state':'상태 불일치','blocked':'차단','clarify':'재질문'}
    for i in ids:
        times=[f"{results[l][i]['model_ms']/1000:.2f}" if i in results[l] else '미측정' for l in LABELS]
        r=results[eight][i]
        lines += [f"| {i} | {r['task']} | "+" | ".join(times)+f" | {status.get(r['status'],r['status'])} |"]
    lines+=['','단위는 초다. T는 추론 스레드 수다. 발화 원문과 각 조건의 판정은 [latency.csv](latency.csv)에서 확인할 수 있다.','',
        '## 실험 해석','',
        f"- 신규 80개 중 T4에서 M5-v2가 Qwen으로 넘긴 47개를 기준으로 블루투스, 음량·공조, 후석 취침, 복합 명령에서 처음 두 발화씩 골랐다. Colab CPU는 {meta['rows_completed']}/80 시점의 기록을 사용했다. 각 문항은 조건별 1회 측정했다.",
        "- 같은 입력과 후보 기능을 쓰는지 검증했다. 노트북은 저장된 E5 후보를 사용하고 Qwen을 새로 실행했다. 비교에는 예열, 실시간 검색, 음성 인식, 실제 차량 동작 시간을 포함하지 않았다.",
        "- Colab CPU는 Intel Xeon 2.00GHz에서 논리 CPU 2개를 할당받았다. 운영체제와 CPU, 전력 상태가 다르고 실행 순서도 고정되어 있으므로 차이 전체를 스레드 수로 설명할 수 없다.",
        f"- 캐시 조건은 같은 서버에서 예열 직후부터 이전 입력과 겹치는 토큰을 재사용했다. 캐시 사용 전후 출력 원문 일치는 {same}/8건이다. "+('판정이 변한 발화는 '+', '.join(changed)+'이다.' if changed else '최종 판정은 8건 모두 같았다.'),
        "- 소수의 어려운 문항만 뽑아 속도를 점검했다. 여기서 구한 성공 비율로 전체 정확도를 추정하기 어렵다. T4의 전체 M5-v2 성공은 48/80건이다. 설정에 따라 출력 길이와 판정이 달라질 수 있다.",
        "- 명령에 즉시 반응해야 하는 시연은 E5와 규칙으로 처리 가능한 요청을 먼저 실행하고, 모호한 경우에는 짧게 되묻는 경로를 권장한다. Qwen을 호출하는 경우에는 공통 입력 재사용을 적용한 뒤 전체 발화에서 다시 검증하는 것이 좋다.",'']
    (a.out/'CPU.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()
