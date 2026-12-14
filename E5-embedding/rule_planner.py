"""Ground Korean command clauses in E5 candidates and fill simulator arguments."""
import re
import unicodedata


TASK_IDS = frozenset({
    "audio.volume", "audio.rear_sleep", "climate.ac", "climate.driver_temp",
    "climate.passenger_temp", "bluetooth.register", "bluetooth.forget",
})
UP = r"올려|올리|올라|높여|높이|키워|키우|크게|증가"
DOWN = r"내려|내리|낮춰|낮추|줄여|줄이|작게|감소"
ON = r"켜|키자|켜기|활성|작동|틀어|틀자"
OFF = r"꺼|끄기|끄자|끄고|해제|비활성|종료"
LINK = re.compile(
    r"그리고|그다음(?:에)?|(?:추가|등록|삭제|해제|설정|조절|맞추|지우|틀|켜|끄|"
    r"올리|내리|줄이|높이|낮추|주|하)고(?=[\s,]|$)|(?:해\s*줘|해줘요|주세요|줘요|줘)[.!?]\s*"
)
PHONE = re.compile(r"(갤럭시|galaxy|아이폰|iphone)\s*([a-z]?\s*\d+(?:\s*(?:프로\s*맥스|프로|울트라|플러스|pro\s*max|pro|ultra|plus))?)", re.I)
NUMBER_WORDS = dict(zip("한 두 세 네 다섯 여섯 일곱 여덟 아홉 열".split(), range(1, 11)))


class Ask(ValueError):
    """The utterance does not supply a unique supported argument."""


def act(key, **args):
    return {"id": key, "args": args}


def clauses(text):
    parts = []
    start = 0
    for match in LINK.finditer(text):
        end = match.start() if match.group().startswith(("그리고", "그다음")) else match.end()
        part = text[start:end].strip(" ,.!?")
        if part:
            parts.append(part)
        start = match.end()
    tail = text[start:].strip(" ,.!?")
    if tail:
        parts.append(tail)
    # A name following a registration request is its argument, not a second action.
    merged = []
    for part in parts:
        if merged and re.match(r"이름[은이]", part):
            merged[-1] += " " + part
        else:
            merged.append(part)
    return merged


def direction(text, positive, negative):
    yes, no = bool(re.search(positive, text)), bool(re.search(negative, text))
    if yes == no:
        return None
    return 1 if yes else -1


def numeric_value(text, key, default_step=None):
    units = r"(?=\s*(?:칸|단계|만큼|도(?:씩|만|를|로|$)))"
    text = re.sub(r"(다섯|여섯|일곱|여덟|아홉|열|한|두|세|네)" + units,
                  lambda m: str(NUMBER_WORDS[m[1]]), text)
    digits = "영일이삼사오육칠팔구"
    def spoken_number(match):
        number = match[0]
        if "십" in number:
            tens, ones = number.split("십")
            return str((digits.index(tens) if tens else 1) * 10 + (digits.index(ones) if ones else 0))
        return str(digits.index(number))
    text = re.sub(r"(?<![가-힣])(?:[일이삼사오육칠팔구]?십[일이삼사오육칠팔구]?|[영일이삼사오육칠팔구])(?=\s*(?:으로|로|도|칸|단계|만큼))",
                  spoken_number, text)
    amounts = list(re.finditer(r"[-+]?\d+(?:\.\d+)?", text))
    if len(amounts) > 1 or (amounts and "." in amounts[0][0]):
        raise Ask("한 번에 하나의 정수 목표값이나 변화량을 말해 주세요.")
    sign = direction(text, UP, DOWN)
    if not amounts:
        if sign is None or default_step is None:
            return None
        offset = sign * default_step
    else:
        number = int(amounts[0][0])
        suffix = text[amounts[0].end():]
        absolute = re.match(r"\s*(?:도|단계|칸)?\s*(?:으?로|에\s*맞)", suffix)
        relative = re.match(r"\s*(?:만큼|칸|단계|도씩)", suffix)
        if absolute or (sign is None and not relative):
            return number
        if sign is None or number < 0:
            raise Ask("올릴지 내릴지와 변화량을 확인해 주세요.")
        offset = sign * number
    return {"ref": key, "base": "planned", "offset": offset}


def phone_key(name):
    return re.sub(r"\s+", "", name.lower().replace("갤럭시", "galaxy").replace("아이폰", "iphone"))


def bluetooth_args(key, text, state):
    deleting = re.search(r"삭제|지워|지우|제거|등록\s*해제", text)
    adding = re.search(r"추가|신규|등록", text) and not deleting
    if key.endswith("register") and adding:
        match = PHONE.search(text)
        named = re.search(r"""["'“‘]([^"'”’]+)["'”’]""", text)
        if not named and not match:
            named = re.search(r"이름(?:은|이)?\s+(.+?)(?:이야|야|입니다|예요|이에요)?$", text)
        if not named and not match:
            raise Ask("추가할 기기의 이름을 알려 주세요.")
        name = named[1] if named else match[0]
        return [act(key, name=name.strip())]
    if not key.endswith("forget") or not deleting:
        return None
    devices = state["bluetooth"]["devices"]
    model = PHONE.search(text)
    if model:
        targets = [d["id"] for d in devices if phone_key(d["name"]) == phone_key(model[0])]
    else:
        targets = [d["id"] for d in devices if phone_key(d["name"]) in phone_key(text)]
    if model or targets:
        if len(targets) != 1:
            raise Ask("삭제할 등록 기기를 하나 지정해 주세요.")
        ids = targets
    elif re.search(r"가장|제일|오래된|오래\s*(?:안|연결)", text) and "오래" in text:
        ids = {"selector": {"collection": "bluetooth.devices", "order": "oldest", "limit": 1}}
    else:
        raise Ask("어느 기기를 삭제할까요? 기기명이나 마지막 연결 기준을 말해 주세요.")
    return [act(key, device_ids=ids)]


def arguments(key, text, state):
    if key.startswith("bluetooth."):
        if re.search(r"블루투스|기기|기계|기종|휴대폰|핸드폰|폰|갤럭시|galaxy|iphone", text, re.I):
            return bluetooth_args(key, text, state)
    elif key == "audio.volume":
        if re.search(r"음량|볼륨|소리|음악|노래|미디어", text):
            value = numeric_value(text, key, default_step=3)
            if value is not None:
                return [act(key, value=value)]
    elif key == "audio.rear_sleep":
        if re.search(r"취침|후석|뒷자리|뒷좌석|뒤에|앞(?:자리|좌석)?에서만", text):
            if re.search(r"다시.*(?:들|듣)|다\s*깼|취침.*(?:꺼|끄|해제)", text):
                return [act(key, value=False)]
            if re.search(r"앞(?:자리|좌석)?에서만|취침.*(?:켜|활성)|(?:뒷자리|뒷좌석|후석).*?(?:조용|스피커.*(?:꺼|끄|쉬))", text):
                return [act(key, value=True)]
    elif key == "climate.ac" and re.search(r"에어컨|냉방|a/c", text, re.I):
        if "비활성" in text:
            return [act(key, value=False)]
        switch = direction(text, ON, OFF)
        if switch:
            return [act(key, value=switch > 0)]
    elif key.endswith("_temp") and re.search(r"온도|난방|히터|영하|\d\s*도", text):
        driver = bool(re.search(r"운전(?:석|자|하는\s*쪽)", text))
        passenger = bool(re.search(r"조수석|동승석", text))
        both = driver == passenger or bool(re.search(r"양쪽|모두|둘\s*다", text))
        if not both and driver != (key == "climate.driver_temp"):
            return None
        value = numeric_value(text, key)
        if value is None:
            raise Ask("설정할 온도를 숫자로 말해 주세요.")
        actions = []
        if both:
            if isinstance(value, dict):
                raise Ask("양쪽 좌석의 목표 온도를 말해 주세요.")
            actions.append(act(key, value=value))
            if not state["climate"]["sync"]:
                other = "climate.driver_temp" if key.endswith("passenger_temp") else "climate.passenger_temp"
                actions.append(act(other, value=value))
        else:
            if state["climate"]["sync"]:
                actions.append(act("climate.sync", value=False))
            actions.append(act(key, value=value))
        return actions
    return None


def interpret(text, snapshot, search, scope="all"):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000:
        raise ValueError("1~2000자의 명령을 입력해 주세요.")
    if scope not in ("all", "tasks"):
        raise ValueError("scope는 all 또는 tasks여야 합니다.")
    text = unicodedata.normalize("NFKC", text).strip()
    steps = []
    actions = []
    state = {**snapshot["state"], "climate": dict(snapshot["state"]["climate"])}
    try:
        for clause in clauses(text):
            result = search(clause, top_k=5, candidate_ids=TASK_IDS if scope == "tasks" else None)
            step = {"text": clause, "candidates": result["candidates"], "selected": None}
            steps.append(step)
            if re.search(r"하지\s*마|지\s*말|지\s*마|말아|[?？]", clause):
                raise Ask("실행할 동작을 긍정문으로 지정해 주세요.")
            for candidate in step["candidates"]:
                if candidate["id"] not in TASK_IDS:
                    continue
                selected = arguments(candidate["id"], clause, state)
                if selected:
                    step["selected"] = candidate["id"]
                    actions.extend(selected)
                    if any(a["id"] == "climate.sync" for a in selected):
                        state["climate"]["sync"] = False
                    break
            else:
                raise Ask("다음 요청의 기능이나 값을 확인해 주세요: " + clause)
        if not actions:
            raise Ask("실행할 요청을 입력해 주세요.")
        decision = {"decision": "plan", "plan": {
            "expected_revision": snapshot["revision"],
            "intent_type": "operation" if any(a["id"].startswith("bluetooth.") for a in actions) else "configuration",
            "actions": actions,
        }}
    except Ask as exc:
        decision = {"decision": "clarify", "message": str(exc)}
    return {"decision": decision, "steps": steps, "scope": scope}
