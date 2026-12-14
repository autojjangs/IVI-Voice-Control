"""Shared EXAONE client and task prompt. M3 provides all seven functions."""
import json, time
import urllib.request
import urllib.error
from common.core import bench, encode, elapsed

PROMPT = (
    '가상 차량 명령을 해석한다. 아래 기능 ID와 인자 규격만 사용한다. JSON 객체 한 개로 응답한다. '
    '출력은 {"decision":"plan","plan":{"actions":[{"id":"기능ID","args":{}}],'
    '"intent_type":"configuration 또는 operation","expected_revision":현재revision}} '
    '또는 {"decision":"clarify","message":"질문"} 이다. '
    '복합 요청은 하나의 계획에 담고 언급하지 않은 설정과 기존 기기는 보존한다. '
    '변화량을 생략한 음량 올림/내림은 ±3이다. SYNC가 켜지면 한 좌석 온도 설정이 양쪽에 반영된다. '
    '마지막 연결 이후 경과일은 last_seen_days이다. 등록 시 발화의 기기 이름을 사용한다.'
)
DEFAULTS = dict(temperature=0, seed=42, max_tokens=512, stream=False,
                cache_prompt=False, response_format={"type":"json_object"},
                chat_template_kwargs={"enable_thinking":False})
def http(port, endpoint, payload=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/{endpoint}",
                                None if payload is None else encode(payload).encode("utf8"),
                                {"Content-Type":"application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"llama.cpp HTTP {exc.code}: {exc.read().decode(errors='replace')[:600]}") from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(f"로컬 모델 서버를 확인하세요. start_exaone.cmd를 먼저 실행하고 로딩 완료 후 재시도하세요. {exc}") from exc

def generate(port, model, text, snap, allowed):
    functions = [f for f in bench.CATALOG if f["id"] in allowed]
    payload = dict(functions=functions, snapshot=snap, text=text)
    body = dict(DEFAULTS, model=model, messages=[
        {"role":"system","content":PROMPT},
        {"role":"user","content":"JSON 실행 계획을 작성하세요.\n"+encode(payload)}])
    start = time.perf_counter()
    answer = http(port,"chat/completions",body)
    ms = elapsed(start)
    if not answer.get("choices"):
        raise SystemExit("서버 응답에 choices가 없습니다. 다른 모델이나 서버가 실행 중인지 확인하세요.")
    choice = answer["choices"][0]
    raw = choice.get("message",{}).get("content") or ""
    meta = {"raw":raw,"finish":choice.get("finish_reason"),"model_ms":ms,
            "usage":answer.get("usage",{}),"timings":answer.get("timings",{})}
    try:
        decision = json.loads(raw)
        if not isinstance(decision,dict) or meta["finish"]=="length":
            raise ValueError("정상 JSON 객체가 아니거나 출력 한도 도달")
    except (ValueError,TypeError):
        meta["invalid_json_or_truncated"] = True
        decision = None
    return decision, meta

