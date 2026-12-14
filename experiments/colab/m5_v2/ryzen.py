"""Run Qwen on a Windows CPU with the exact frozen DriveScript M5-v2 prompt and E5 candidates.
Usage: python ryzen.py --model ... --threads 8 4 2
No packages, network downloads, cloud calls or system settings required.
"""
import argparse, json, os, platform, shutil, socket, statistics, subprocess, tempfile, time, zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import run_m5_v2 as ds
HERE=Path(__file__).resolve().parent
T4="DriveScript_QwenC_3b6ed4a291_new80_1x_k5_cuda_cuda_trial1.zip"
def pick_server():
    options=[Path(shutil.which("llama-server") or "not-installed")]
    local=Path.home()/"AppData/Local/Microsoft/WinGet/Packages"
    options.extend(local.glob("ggml.llamacpp_*/llama-server.exe"))
    return next((p.resolve() for p in options if p.is_file()),None)
def locate_model():
    for root in (HERE,HERE/"models",Path.home()/"Downloads",Path.home()/"Desktop",Path.cwd()):
        path=root/ds.MODEL_FILE
        if path.is_file():return path.resolve()
def cpu_name():
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    return platform.processor()
def cases_and_refs(path,selection):
    with zipfile.ZipFile(path) as z:
        c=json.loads(z.read(next(k for k in z.namelist() if k.startswith("M5_v2_") and k.endswith("/config.json"))))
        rr=json.loads(z.read(next(k for k in z.namelist() if k.startswith("M5_v2_") and k.endswith("/cases.json"))))
    assert ds.MODEL_SHA==c["gguf"]["sha256"] and ds.PLAN_PROMPT==c["prompt"] and ds.DEFAULTS==c["generation"]
    cases=ds.get_cases("new80")
    assert ds.fingerprint(ds.encode(cases).encode())==c["protocol"]["sha256"] and len(rr)==len(cases)==80
    tasks={}
    pairs=[]
    for case,r in zip(cases,rr):
        assert case["text"]==r["text"] and case["id"]==r["id"]
        if r["route"]=="slm":
            pairs.append((case,r))
            tasks.setdefault(case["task"],[]).append((case,r))
    if selection=="all":return pairs
    if selection=="first":return pairs[:1]
    if selection=="screen":return [seq[0] for seq in tasks.values()]
    if selection=="eight":return [seq[i] for i in range(2) for seq in tasks.values()]
    raise ValueError(selection)
@contextmanager
def engine(binary,model,threads,log):
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    cmd=[str(binary),"-m",str(model),"--alias",ds.ALIAS,"--host","127.0.0.1","--port",str(port),
         "-t",str(threads),"-tb",str(threads),"-c","8192","-np","1","--jinja","--no-webui","--device","none","-ngl","0"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="")
    with log.open("wb") as out:
        p=subprocess.Popen(cmd,env=env,cwd=binary.parent,stdout=out,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        end=time.monotonic()+160
        while time.monotonic()<end and p.poll() is None:
            try:
                if ds.http(port,"health",timeout=2).get("status")=="ok":break
            except (OSError,RuntimeError,ValueError):pass
            time.sleep(.25)
        else:raise RuntimeError(log.read_text(errors="replace")[-1300:])
        models=ds.http(port,"v1/models")["data"]
        assert len(models)==1 and models[0]["id"]==ds.ALIAS
        check=ds.http(port,"v1/chat/completions",dict(model=ds.ALIAS,max_tokens=1,temperature=0,
                      messages=[{"role":"user","content":"OK"}],stream=False),timeout=120)
        assert check.get("choices")
        t=time.perf_counter()
        _,warm=ds.generate(port,"음악 볼륨을 11로 설정해 줘.",ds.server.Vehicle().snapshot(),ds.IDS)
        print(f"warmup excluded · {threads}t · {(time.perf_counter()-t):.2f}s",flush=True)
        yield port
    finally:
        if p.poll() is None:
            p.terminate()
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
def run_case(case,ref,port,n,search_live=None):
    sent=[]
    def search(q,top_k,candidate_ids):
        if search_live:return search_live(q,top_k,candidate_ids)
        return {"candidates":ref["candidates"][q]}
    def call(text,snapshot,allowed):
        if search_live is None:assert sorted(allowed)==ref["model_ids"]
        sent.append(ds.fingerprint(ds.encode(ds.pilot_body(text,snapshot,allowed,"C")).encode()))
        return ds.generate(port,text,snapshot,allowed)
    r=ds.evaluate(case,"M5-v2",1,search,call,SimpleNamespace(k=5,min_gap=None,min_score=None))
    if search_live is None:assert len(sent)==1 and r["route"]=="slm"
    tr=r['trace']
    tm=tr.get('timings',{})
    us=tr.get('usage',{})
    return dict(id=r["id"],task=r["task"],text=r["text"],threads=n,route=r["route"],status=r["status"],
         correct=r["correct"],model_ms=tr.get("model_ms"),decision_ms=r["ms"],search_ms=r["search_ms"],
         prompt_ms=tm.get("prompt_ms"),generation_ms=tm.get("predicted_ms"),prompt_tokens=us.get("prompt_tokens"),
         output_tokens=us.get("completion_tokens"),token_s=tm.get("predicted_per_second"),cached=tm.get("cache_n"),
         actions=r["actions"],reason=r["reason"],finish=tr.get("finish"),raw=tr.get("raw"),
         request_sha=sent[0] if sent else None,ref_match=(tr.get('raw')==ref['trace'].get("raw")),t4_status=ref["status"],
         t4_model_ms=ref["trace"].get("model_ms"),same_candidates=r["retrieved_ids"]==ref["retrieved_ids"])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    if not __debug__:raise RuntimeError("Run without -O so the input and output checks are enabled.")
    parser.add_argument("--threads",type=int,nargs="+",default=[8,4,2])
    parser.add_argument("--cache-prompt",action="store_true",
                        help="Separate latency test with prefix reuse on the same server. Starts from warm-up.")
    parser.add_argument("--select",choices=["screen","eight","first","all"],default="eight")
    parser.add_argument("--model",type=Path,default=locate_model())
    parser.add_argument("--server",type=Path,default=pick_server())
    parser.add_argument("--archive",type=Path,default=next((p for p in (HERE/T4,HERE/"results"/T4) if p.is_file()),HERE/T4))
    parser.add_argument("--output",type=Path,default=HERE/"ryzen_results")
    args=parser.parse_args()
    if not args.server or not args.model:raise FileNotFoundError("Specify --model and --server if not in default paths.")
    binary=args.server.resolve()
    model=args.model.resolve()
    if ds.sha_file(model)!=ds.MODEL_SHA:raise ValueError("Qwen GGUF checksum mismatch.")
    v=subprocess.run([str(binary),"--version"],capture_output=True,text=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    version=(v.stdout+v.stderr).strip()
    assert v.returncode==0 and "13171" in version
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    # Unpack the pinned simulator in a short-lived path, not under a deep checkout.
    with tempfile.TemporaryDirectory() as tmp:
        ds.preflight(Path(tmp))
        measure(args, root, binary, model, version)

def measure(args,root,binary,model,version):
    pairs=cases_and_refs(args.archive,args.select)
    if args.cache_prompt:
        ds.DEFAULTS=dict(ds.DEFAULTS,cache_prompt=True)
    print(cpu_name(),version,"selected",[case["id"] for case,_ in pairs],flush=True)
    for n in args.threads:
        assert 0<n<=os.cpu_count()
        folder=root/(f"{args.select}_{n}t"+("_cache" if args.cache_prompt else ""))
        folder.mkdir(parents=True,exist_ok=True)
        cfg=dict(cpu=cpu_name(),logical_cpus=os.cpu_count(),threads=n,batch_threads=n,device="cpu",gpu_layers=0,
                 runtime=version,os=platform.platform(),model=ds.MODEL_FILE,model_sha=ds.MODEL_SHA,alias=ds.ALIAS,
                 runner=ds.RUNNER_ID,archive_sha=ds.sha_file(args.archive),prompt_sha=ds.C_PROMPT_SHA,generation=ds.DEFAULTS,
                 e5="recorded candidate IDs and scores, no live embedding",test=[case["id"] for case,_ in pairs])
        metrics=folder/"cases.json"
        conf=folder/"config.json"
        if conf.exists():assert json.loads(conf.read_bytes())==cfg
        else:ds.save_json(conf,cfg)
        rows=json.loads(metrics.read_bytes()) if metrics.exists() else []
        assert [r['id'] for r in rows]==cfg['test'][:len(rows)]
        if args.cache_prompt and 0<len(rows)<len(pairs):
            raise RuntimeError("Partial cached run. Use a fresh --output folder to preserve prefix history.")
        if len(rows)<len(pairs):
            print(f"{n}t CPU start",flush=True)
            with engine(binary,model,n,folder/"server.log") as port:
                for case,ref in pairs[len(rows):]:
                    r=run_case(case,ref,port,n)
                    rows.append(r)
                    ds.save_json(metrics,rows)
                    print(n,r["id"],r["status"],r["model_ms"],"ms",r['prompt_ms'],r['generation_ms'],r['output_tokens'],flush=True)
        print("median",n,statistics.median(r["model_ms"] for r in rows),flush=True)
if __name__=="__main__":main()
