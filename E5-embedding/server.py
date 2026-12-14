"""Local-only virtual vehicle API. No real vehicle connection, no AI inference."""
import json, copy, pathlib, threading, secrets, time, math, sys, os
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlsplit
ROOT=pathlib.Path(__file__).parent
EXPANDED='--expanded' in sys.argv or os.environ.get('DRIVESCRIPT_VEHICLE_MODE')=='expanded'
CAT=json.loads((ROOT/('capabilities_expanded.json' if EXPANDED else 'capabilities.json')).read_text(encoding='utf-8')); REG={x['id']:x for x in CAT['capabilities']}
INITIAL=json.loads((ROOT/('initial_state_expanded.json' if EXPANDED else 'initial_state.json')).read_text(encoding='utf-8'))
def get(s,path):
 for k in path.split('.'):
  if isinstance(s,list):s=next(x for x in s if x.get('id')==k)
  elif k=='derived' and 'runtime' in s:s=derived(s)
  else:s=s[k]
 return s
def setpath(s,path,v):
 a=s;ks=path.split('.')
 for k in ks[:-1]:a=a[k]
 a[ks[-1]]=v
def flatten(s,p=''):
 out={}
 for k,v in s.items():
  q=p+'.'+k if p else k
  if isinstance(v,dict):out.update(flatten(v,q))
  else:out[q]=v
 return out
def diff(a,b):
 x,y=flatten(a),flatten(b)
 return [{'path':k,'before':x.get(k),'after':y.get(k)} for k in sorted(x.keys()|y.keys()) if x.get(k)!=y.get(k) and k!='runtime.revision']
def check(v,sp):
 t=sp['type']; ok=(type(v)==bool if t=='boolean' else type(v)==int if t=='integer' else type(v) in (int,float) and math.isfinite(v) if t=='number' else isinstance(v,str) and 0<len(v)<=sp.get('max_length',80) if t=='string' else any(type(v)==type(i) and v==i for i in sp['values']) if t=='enum' else isinstance(v,list) and len(v)>0 and len(v)<=6 and all(isinstance(x,str) for x in v) if t=='array' else False)
 if not ok or (t in ('integer','number') and not sp.get('min',-math.inf)<=v<=sp.get('max',math.inf)):raise ValueError('인자 형식 또는 범위 오류: '+str(v))
def resolve(v,s,initial):
 # generic selectors and relative expressions. planned=current working snapshot
 if isinstance(v,dict) and 'selector' in v:
  if set(v)!={'selector'}:raise ValueError('selector 형식 오류')
  q=v['selector']
  if not isinstance(q,dict) or set(q)-{'collection','where','order','limit'} or q.get('collection')!='bluetooth.devices':raise ValueError('지원하지 않는 대상 선택')
  ds=copy.deepcopy(s['bluetooth']['devices']); conditions=q.get('where',[])
  if not isinstance(conditions,list):raise ValueError('where 배열 필요')
  for c in conditions:
   if not isinstance(c,dict) or set(c)!={'field','op','value'} or c['field'] not in ('id','name','phone','audio','last_seen_days') or c['op'] not in ('eq','ne','ge','le'):raise ValueError('지원하지 않는 선택 조건')
   field,op,value=c['field'],c['op'],c['value']
   if field in ('phone','audio') and (type(value)!=bool or op not in ('eq','ne')):raise ValueError('연결 상태 조건 오류')
   if field=='last_seen_days' and (type(value)!=int or value<0):raise ValueError('연결 이력 조건 오류')
   if field in ('id','name') and (not isinstance(value,str) or op not in ('eq','ne')):raise ValueError('기기 문자열 조건 오류')
   if field=='last_seen_days' and any(d[field] is None for d in ds):raise ValueError('연결 이력이 없는 기기 포함: 대상 확인 필요')
   ds=[d for d in ds if {'eq':lambda x:x==value,'ne':lambda x:x!=value,'ge':lambda x:x>=value,'le':lambda x:x<=value}[op](d[field])]
  if 'order' in q:
   if q['order'] not in ('oldest','newest') or any(d['last_seen_days'] is None for d in ds):raise ValueError('연결 이력 정렬 불가')
   ds.sort(key=lambda d:d['last_seen_days'],reverse=q['order']=='oldest')
  if 'limit' in q:
   n=q['limit'];
   if type(n)!=int or not 1<=n<=6:raise ValueError('limit 범위 오류')
   if 'order' not in q and len(ds)>n:raise ValueError('선택 기준 불명확')
   if 'order' in q and len(ds)>n and ds[n-1]['last_seen_days']==ds[n]['last_seen_days']:raise ValueError('동일 연결 이력 후보: 추가 확인 필요')
   ds=ds[:n]
  return [d['id'] for d in ds]
 if isinstance(v,dict):
  if set(v)!={'ref','offset','base'} or v['base'] not in ('initial','planned') or type(v['offset']) not in (int,float) or not math.isfinite(v['offset']):raise ValueError('잘못된 상대값 표현')
  base=get(initial if v['base']=='initial' else s,v['ref'])
  if type(base) not in (int,float):raise ValueError('숫자 참조 필요')
  return base+v['offset']
 return v
def derived(s):
 a=s['audio']; r=s['runtime']; vol=a['volume'] if a['playing'] else 0
 # illustrative effects only: not measured physical SPL or OEM algorithm
 speed_gain={'끄기':0,'약하게':1,'보통':2,'강하게':3}[a['speed_volume']] if s['vehicle']['speed']>=60 else 0
 vol=min(45,vol+speed_gain) if a['playing'] else 0
 if r['nav_speaking'] and a['nav_priority'] and not r['projection_active']:vol=round(vol*.4,1)
 front=min(vol,r['rear_sleep_front_limit']) if a['rear_sleep'] else round(vol*(1-max(0,a['fader'])/10),1)
 rear=0 if a['rear_sleep'] else round(vol*(1-max(0,-a['fader'])/10),1)
 return {'front_output_sim':front,'rear_output_sim':rear,'nav_audible':r['nav_speaking'] and (not r['call_active'] or a['nav_during_call']),'incoming_call_behavior':'hold' if s['connection']['privacy'] else 'normal','personal_info_visible':not(s['connection']['privacy'] or s['privacy']['valet']),'map_auto_return_eligible':r['destination_set'] and s['vehicle']['speed']>0 and not r['projection_active'],'media_source':a['source']}
class Vehicle:
 def __init__(self):self.state=copy.deepcopy(INITIAL);self.pending={};self.log=[];self.lock=threading.RLock()
 def snapshot(self):return {'state':copy.deepcopy(self.state),'derived':derived(self.state),'revision':self.state['runtime']['revision']}
 def _check_conditions(self,r,s):
  for c in r['preconditions']:
   ok={'parked':s['vehicle']['gear']=='P' and s['vehicle']['speed']==0,'ignition':s['vehicle']['ignition'],'authenticated':s['auth']['authenticated'],'connect_active':s['auth']['connect_active'],'profile_linked':s['auth']['profile_linked']}.get(c,False)
   if not ok:raise ValueError('실행 조건 불충족: '+c)
 def _apply(self,s,r,a):
  id=r['id']
  if r['kind']=='set':
   v=a['value'];setpath(s,r['state_path'],v)
   if id=='climate.sync' and v:s['climate']['passenger_temp']=s['climate']['driver_temp']
   if id in ['climate.driver_temp','climate.passenger_temp'] and s['climate']['sync']:
    s['climate']['passenger_temp' if id.endswith('driver_temp') else 'driver_temp']=v
   if id=='tailgate.height' and v=='사용자 높이 설정' and not s['tailgate']['custom_height_saved']:raise ValueError('사용자 높이 미저장: 완전 열림 위험으로 보류 (연구 정책)')
   if id=='layout.standby' and v=='디지털 액자' and not s['auth']['connect_active']:raise ValueError('Kia Connect 활성화 필요')
   return None
  if id=='bluetooth.list':return copy.deepcopy(s['bluetooth']['devices'])
  if id=='bluetooth.register':
   ds=s['bluetooth']['devices'];
   if len(ds)>=6:raise ValueError('최대 6개 등록')
   if any(d['name']==a['name'] for d in ds):raise ValueError('동일 이름 등록은 데모에서 금지')
   ds.append({'id':'BT-'+secrets.token_hex(4),'name':a['name'],'phone':False,'audio':False,'last_seen_days':None});return
  if id.startswith('bluetooth.'):
   ds=s['bluetooth']['devices']; ids=a.get('device_ids',[a.get('device_id')]);
   if len(set(ids))!=len(ids) or not all(any(d['id']==i for d in ds) for i in ids):raise ValueError('없는 기기 또는 중복 대상')
   if id=='bluetooth.forget':s['bluetooth']['devices']=[d for d in ds if d['id'] not in ids];return
   d=next(d for d in ds if d['id']==ids[0]); profiles=['phone','audio'] if a['profile']=='both' else [a['profile']]
   for pr in profiles:
    if id=='bluetooth.connect':
     # single active phone, up to two audio connections; no silent eviction
     if pr=='phone':
      for other in ds:other['phone']=False
     elif sum(x['audio'] for x in ds if x is not d)>=2:raise ValueError('오디오 연결 2개 한도: 연결 해제 대상 지정 필요')
     d[pr]=True;d['last_seen_days']=0
    else:d[pr]=False
   return
  if id in ('tailgate.open','tailgate.close'):
   if not s['tailgate']['enabled']:raise ValueError('파워 테일게이트 비활성화')
   s['tailgate']['open']=id.endswith('.open');return
  if id=='privacy.valet':s['privacy']['valet']=a['enabled'];return
  raise ValueError('미구현 동작')
 def preview(self,plan):
  with self.lock:
   try:
    if not isinstance(plan,dict) or set(plan)-{'actions','preserve','expected_revision','intent_type','query'}:raise ValueError('잘못된 plan 필드')
    if plan.get('expected_revision')!=self.state['runtime']['revision']:raise ValueError('상태 revision 불일치; 다시 조회')
    actions=plan.get('actions'); preserve=plan.get('preserve',[])
    if not isinstance(actions,list) or not 1<=len(actions)<=16 or not isinstance(preserve,list) or not all(isinstance(x,str) for x in preserve):raise ValueError('actions 1~16개, preserve 경로 배열 필요')
    s=copy.deepcopy(self.state); before=copy.deepcopy(s); queries=[]; resolved=[]; confirmations=[]
    for item in actions:
     if not isinstance(item,dict) or set(item)!={'id','args'}:raise ValueError('action에는 id, args만 허용')
     r=REG.get(item['id']);
     if not r or not r['implemented']:raise ValueError('미지원/미구현 기능: '+str(item['id']))
     if s['privacy']['valet'] and not (r['id']=='privacy.valet' and item['args']=={'enabled':False}):raise ValueError('발레 모드 조작 제한')
     self._check_conditions(r,s)
     if not isinstance(item['args'],dict) or set(item['args'])!=set(r['parameters']):raise ValueError('필수 인자 불일치: '+r['id'])
     a={k:resolve(v,s,before) for k,v in item['args'].items()}
     for k,v in a.items():check(v,r['parameters'][k])
     if r['id'] in ('tailgate.open','tailgate.close') and plan.get('intent_type')!='physical':raise ValueError('설정/미확정 의도에서 물리 동작 금지')
     if r['risk'] in ('medium','high'):confirmations.append(r['name'])
     value=self._apply(s,r,a);resolved.append({'id':r['id'],'args':a})
     if value is not None:queries.append({'id':r['id'],'result':value})
    for path in preserve:
     if get(before,path)!=get(s,path):raise ValueError('보존 조건 위반: '+path)
    # intrinsic invariant: configuration-only plans cannot move tailgate
    if plan.get('intent_type')=='configuration' and before['tailgate']['open']!=s['tailgate']['open']:raise ValueError('테일게이트 물리 상태 변경 금지')
    token=secrets.token_urlsafe(18);self.pending={k:v for k,v in self.pending.items() if time.monotonic()-v['time']<120};self.pending[token]={'time':time.monotonic(),'revision':before['runtime']['revision'],'next':s,'confirm':bool(confirmations),'resolved':resolved,'queries':queries}
    return {'status':'confirmation_required' if confirmations else 'ready','token':token,'revision':before['runtime']['revision'],'resolved_actions':resolved,'diff':diff(before,s),'derived_before':derived(before),'derived_after':derived(s),'confirmation_items':confirmations,'query_results':queries,'note':'가상 실행 예측; 의미 해석의 정답 여부는 외부 NLP 및 평가 담당'}
   except (ValueError,KeyError,TypeError,IndexError,StopIteration) as e:return {'status':'blocked','reason':str(e),'diff':[]}
 def decision(self,request):
  # Model-facing envelope: uncertainty is a first-class result, never auto-executed.
  if not isinstance(request,dict):return {'status':'blocked','reason':'decision object 필요'}
  status=request.get('decision')
  if status in ('clarify','unsupported'):
   if not isinstance(request.get('message'),str) or not request['message'].strip():return {'status':'blocked','reason':'안내 문구 필요'}
   if 'plan' in request:return {'status':'blocked','reason':'실행 보류 응답에 plan 포함 불가'}
   return {'status':status,'message':request['message'],'options':request.get('options',[]),'diff':[]}
  if status=='plan':return self.preview(request.get('plan'))
  return {'status':'blocked','reason':'알 수 없는 decision'}
 def execute(self,token,confirmed=False):
  with self.lock:
   x=self.pending.pop(token,None)
   if not x or time.monotonic()-x['time']>120 or x['revision']!=self.state['runtime']['revision']:return {'status':'blocked','reason':'만료 또는 상태 변경; 재검증 필요'}
   if x['confirm'] and confirmed is not True:return {'status':'blocked','reason':'사용자 확인 필요; 미실행'}
   before=self.state;self.state=x['next'];self.state['runtime']['revision']=before['runtime']['revision']+1;self.pending.clear();out={'status':'executed','diff':diff(before,self.state),'query_results':x['queries'],**self.snapshot()};self.log.append({'revision':out['revision'],'actions':x['resolved'],'diff':out['diff']});return out
 def context(self,p):
  # experiment-only, deliberately separate from NLP action API
  with self.lock:
   s=copy.deepcopy(self.state);allowed={'vehicle.gear':['P','D'],'vehicle.speed':(0,140),'vehicle.ignition':True,'auth.profile_linked':True,'auth.connect_active':True,'auth.authenticated':True,'runtime.nav_speaking':True,'runtime.call_active':True,'runtime.destination_set':True,'runtime.projection_active':True,'tailgate.custom_height_saved':True,'runtime.screen':['home','media','map'],'runtime.media_screen_seconds':(0,600),'runtime.map_drag_seconds':(0,600)}
   try:
    if not isinstance(p,dict):raise ValueError('object 필요')
    for k,v in p.items():
     a=allowed[k];sp={'type':'boolean'} if type(a)==bool else {'type':'enum','values':a} if isinstance(a,list) else {'type':'integer','min':a[0],'max':a[1]};check(v,sp);setpath(s,k,v)
    if s['vehicle']['gear']=='P' and s['vehicle']['speed']!=0:raise ValueError('P단은 속도 0 필요')
    if not self.state['vehicle']['ignition'] and s['vehicle']['ignition']:
     if s['general']['no_autoplay']:s['audio']['playing']=False
     if s['audio']['auto_reduce']:s['audio']['volume']=min(s['audio']['volume'],s['runtime']['startup_reduce_threshold'])
    if self.state['vehicle']['ignition'] and not s['vehicle']['ignition'] and not s['general']['keep_media']:s['audio']['playing']=False
    if s['nav']['auto_return'] and derived(s)['map_auto_return_eligible'] and s['runtime']['screen']=='media' and s['runtime']['media_screen_seconds']>=s['nav']['auto_return']:s['runtime']['screen']='map'
    s['runtime']['revision']=self.state['runtime']['revision']+1;self.state=s;self.pending.clear();return {'status':'updated',**self.snapshot()}
   except (KeyError,ValueError,TypeError) as e:return {'status':'blocked','reason':str(e)}
 def reset(self):
  with self.lock:
   rev=self.state['runtime']['revision']+1;self.state=copy.deepcopy(INITIAL);self.state['runtime']['revision']=rev;self.pending.clear();self.log.clear();return self.snapshot()
V=Vehicle()
from embedding_search import CapabilitySearch
from rule_planner import interpret
SEARCH = CapabilitySearch(CAT['capabilities'])
class Handler(BaseHTTPRequestHandler):
 def sendj(self,x,code=200):
  b=json.dumps(x,ensure_ascii=False,allow_nan=False).encode();self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_GET(self):
  path=urlsplit(self.path).path
  if path=='/':
   b=(ROOT/'index.html').read_bytes();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
  elif path=='/api/capabilities':self.sendj(CAT)
  elif path=='/api/state':self.sendj(V.snapshot())
  elif path=='/api/history':self.sendj(V.log)
  else:self.sendj({'error':'not found'},404)
 def do_POST(self):
  try:
   n=int(self.headers.get('Content-Length',0));
   if n>100000:raise ValueError('body too large')
   x=json.loads(self.rfile.read(n) or b'{}');path=urlsplit(self.path).path
   if path in ('/api/search','/api/rule-plan'):
    if not isinstance(x,dict):raise ValueError('JSON object 필요')
    try:
     if path=='/api/search':out=SEARCH.search(x.get('text'),x.get('top_k',5))
     else:
      with V.lock:snapshot=V.snapshot()
      out=interpret(x.get('text'),snapshot,SEARCH.search,x.get('scope','all'))
      out['preview']=V.decision(out['decision'])
    except (ValueError,TypeError):raise
    except Exception as exc:
     self.log_error('Embedding runtime: %s',exc)
     return self.sendj({'status':'unavailable','reason':'임베딩 모델을 열 수 없습니다. setup_embedding.ps1 설치 후 start_windows.bat로 실행해 주세요.'},503)
   elif path=='/api/preview':out=V.preview(x)
   elif path=='/api/decision':out=V.decision(x)
   elif path=='/api/execute':out=V.execute(x.get('token'),x.get('confirmed',False))
   elif path=='/api/context':out=V.context(x)
   elif path=='/api/reset':out=V.reset()
   else:return self.sendj({'error':'not found'},404)
   self.sendj(out)
  except Exception as e:self.sendj({'status':'blocked','reason':str(e)},400)
if __name__=='__main__':
 import sys
 port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
 httpd=ThreadingHTTPServer(('127.0.0.1',port),Handler)
 port=httpd.server_port
 print(f'DriveScript: http://127.0.0.1:{port} (local simulator only)',flush=True)
 if '--open' in sys.argv:
  import webbrowser
  threading.Thread(target=lambda:webbrowser.open(f'http://127.0.0.1:{port}/'),daemon=True).start()
 httpd.serve_forever()
