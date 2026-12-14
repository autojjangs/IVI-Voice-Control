"""Rebuild/check the three case matrices from local evidence. No network or inference."""
from pathlib import Path
from collections import Counter
from statistics import median
import csv, io, json, re, zipfile, hashlib, argparse
root=Path(__file__).resolve().parents[1]
lab=root/'experiments/colab'
def check(ok,msg):
    if not ok:raise ValueError(str(msg))
def load(p):return json.loads((root/p).read_bytes())
def one(name,pattern):
    f,=(lab/name/'results').glob(pattern)
    return f
def archived(f,prefix):
    with zipfile.ZipFile(f) as z:
        name,=[k for k in z.namelist() if k.startswith(prefix) and k.endswith('/cases.json')]
        return json.loads(z.read(name))
def write_or_check(name,rows,write):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    dest=root/'results'/name
    if write:dest.write_bytes(s.getvalue().encode('utf-8-sig'))
    check(dest.read_text(encoding='utf-8-sig')==s.getvalue(),name+' differs')
    print(name,len(rows),'rows OK')
def matrix(group,subset,expected):
    for m,records in group.items():
        check([(r['id'],r['text']) for r in records]==[(r['id'],r['text']) for r in subset],m+' case order or text')
        check(sum(r['correct'] for r in records)==expected[m],m+' successes')
    out=[]
    for i,d in enumerate(subset):
        row=dict(d)
        for m,rr in group.items():
            r=rr[i]
            row[m+'_status']=r['status']
            row[m+'_ms']=r['ms']
            row[m+'_route']=r.get('route','')
            row[m+'_actions']=json.dumps(r['actions'],ensure_ascii=False,separators=(',',':'))
        out.append(row)
    return out
def main(write):
    for f in lab.glob('*/results/SHA256SUMS'):
        for line in f.read_text().splitlines():
            digest,name=line.split('  ',1)
            check(hashlib.sha256((f.parent/name).read_bytes()).hexdigest()==digest,name)
    # Input consistency for the Windows run and the Colab runner.
    pc=load('experiments/M1_TFIDF/results/v3_5x_base/config.json')['protocol']
    for key,digest in pc['sources'].items():
        check(hashlib.sha256((root/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,key)
    with zipfile.ZipFile(one('m5_v2','*new80*cpu*.zip')) as z:
        conf=json.loads(z.read(next(n for n in z.namelist() if n.startswith('M5_v2_') and n.endswith('/config.json'))))
    for key,digest in conf['protocol']['inputs'].items():
        check(hashlib.sha256((root/'E5-embedding'/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest,key)
    data=load('E5-embedding/eval_text_v3.json')['cases']
    pilot={r['id'] for r in load('E5-embedding/eval_text_v2.json')['cases']}
    check(len(pilot)==20 and len(data)==len(set(d['id'] for d in data))==100,'split')
    md=(root/'Embedding_test.md').read_text(encoding='utf8')
    g=[x.strip('|').strip().split(' | ') for x in md.splitlines() if re.match(r'^\| \d-\d+ ',x)]
    m1=load('experiments/M1_TFIDF/results/v3_5x_base/cases.json')
    check(len(m1)==500 and sum(r['correct'] for r in m1)==220,'M1')
    check(len(g)==100 and all(x[4]=='성공' for x in g) and sum(x[2]=='성공' for x in g)==45,'original reference')
    cases=[]
    for d,x in zip(data,g):
        rows=[r for r in m1 if r['id']==d['id']]
        check(d['id']==x[0] and d['text']==x[1] and [r['repeat'] for r in rows]==[1,2,3,4,5] and all(r['text']==d['text'] for r in rows),x[0])
        cases.append(dict(id=x[0],task=rows[0]['task'],text=x[1],subset='pilot20' if x[0] in pilot else 'new80',
            ref_M1_first=rows[0]['status'],ref_M1_median_ms=round(median(r['ms'] for r in rows),3),
            ref_E5_first=x[2],ref_E5_median_ms=x[3].replace(',',''),ref_GPT_first=x[4],ref_GPT_median_ms=x[5].replace(',',''),ref_GPT_success=x[6]))
    write_or_check('reference100.csv',cases,write)
    v2=[r for r in cases if r['subset']=='pilot20']
    v3=[r for r in cases if r['subset']=='new80']
    check(len(v2)==20 and Counter(d['task'] for d in v3)=={k:20 for k in ('블루투스','음량·공조','후석 취침','복합 명령')},'distribution')
    p={'M3'+a:archived(one('m3','DriveScript_M3*.zip'),'M3_SLM/'+a) for a in 'ABC'}
    p.update({m:archived(one('m4_m5','*.zip'),m+'_') for m in ['M4','M5']})
    p['M5-v2']=archived(one('m5_v2','*_v2_1x*.zip'),'M5_v2_')
    check(p['M3A']==archived(one('m3','*r2_schema*.zip'),'M3_SLM/'),'original prompt A')
    write_or_check('pilot20.csv',matrix(p,v2,dict(zip(p,[0,7,8,6,12,17]))),write)
    g={}
    for device,pattern in [('T4','*new80*cuda*.zip'),('CPU','*new80*cpu*.zip')]:
        f=one('m5_v2',pattern)
        for k,prefix in [('M1','M1_'),('M2','M2_'),('M5','M5_Selective'),('M5-v2','M5_v2_')]:
            if device=='CPU' and k=='M5':continue
            g[device+'_'+k]=archived(f,prefix)
    results=matrix(g,v3,dict(zip(g,[28,29,38,48,28,29,49])))
    a,b,h=g['T4_M2'],g['T4_M5'],g['T4_M5-v2']
    check(Counter(y['status'] for x,y in zip(a,h) if x['status']=='clarify')==dict(success=19,wrong_state=23,blocked=4,clarify=1),'fallback')
    check(sum(x['route']!=y['route'] for x,y in zip(b,h))==15 and not any(x['correct'] and not y['correct'] for x,y in zip(b,h)),'policy')
    check(all(x['retrieved_ids']==y['retrieved_ids'] and not y['missing_expected_ids'] for x,y in zip(b,h)),'candidates')
    for r,m2,m5,v in zip(results,a,b,h):
        r['T4_delta_vs_M5']=int(v['correct'])-int(m5['correct'])
        r['T4_M2_clarify_outcome']=v['status'] if m2['status']=='clarify' else ''
    write_or_check('new80.csv',results,write)
    check(len(load('results/diagnostics/EXAONE_2/cases.json'))==2,'EXAONE diagnostics')
    check(len(load('results/diagnostics/M5_CPU_15/cases.json'))==15,'interrupted CPU')
    for k,rows in g.items():print(k,dict(Counter(r['status'] for r in rows)),round(median(r['ms'] for r in rows),3),'ms')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true',help='Regenerate CSV files after validating inputs')
    main(p.parse_args().write)
