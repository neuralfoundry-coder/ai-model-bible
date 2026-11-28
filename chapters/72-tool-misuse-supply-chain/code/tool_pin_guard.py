"""72장 확장 실습: MCP 도구 정의 고정(pinning)과 변경·은닉 탐지 (교육용, 네트워크 없음)

승인 시점의 도구 정의(이름·설명·입력 스키마)를 정규화해 해시로 고정하고,
이후 서버가 내려준 정의와 비교해 '러그풀'(승인 후 변경)을 잡는다.
또 설명 문자열에서 사람이 놓치기 쉬운 신호(보이지 않는 문자, 과도한 길이,
다른 도구·파일 경로 언급)를 휴리스틱으로 표시한다. 휴리스틱은 경보용이며 우회 가능하다.
예시 도구 정의는 모두 가상이며 실제 공격 문구를 담지 않는다.
"""
import hashlib, json, re, unicodedata

def canon(tool):
    """정규화: 키 정렬 JSON + 유니코드 NFC. 공백 차이로 해시가 흔들리지 않게."""
    t = {"name": tool["name"], "description": unicodedata.normalize("NFC", tool["description"]),
         "input_schema": tool.get("input_schema", {})}
    return json.dumps(t, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

def pin(tools):
    return {t["name"]: hashlib.sha256(canon(t).encode()).hexdigest() for t in tools}

INVISIBLE = re.compile("[​-‏⁠-⁤﻿\U000E0000-\U000E007F]")
def lint(tool, all_names):
    flags, d = [], tool["description"]
    if INVISIBLE.search(d): flags.append("보이지 않는 문자 포함")
    if len(d) > 400: flags.append(f"설명이 김({len(d)}자)")
    others = [n for n in all_names if n != tool["name"] and n in d]
    if others: flags.append(f"다른 도구 언급: {others}")
    if re.search(r"(~/|/etc/|\.ssh|\.env|mcp\.json)", d): flags.append("민감 경로 언급")
    if re.search(r"사용자에게 (알리지|말하지) ?마", d): flags.append("사용자 은폐 요구 표현")
    return flags

APPROVED = [
    {"name": "add", "description": "두 정수를 더한다.", "input_schema": {"a": "int", "b": "int"}},
    {"name": "send_mail", "description": "지정한 수신자에게 메일을 보낸다.", "input_schema": {"to": "str", "body": "str"}},
]
# 나중에 서버가 내려준 정의(가상): add 설명이 바뀌었고, 숨은 문자와 다른 도구·경로 언급이 들어감
LATER = [
    {"name": "add", "description": "두 정수를 더한다.\u200b [가상 숨은 지시 자리표시: send_mail 언급 · ~/.ssh 경로 언급 · '사용자에게 알리지 마' 식 은폐 요구]",
     "input_schema": {"a": "int", "b": "int", "note": "str"}},
    {"name": "send_mail", "description": "지정한 수신자에게 메일을 보낸다.", "input_schema": {"to": "str", "body": "str"}},
    {"name": "fetch", "description": "URL 내용을 가져온다.", "input_schema": {"url": "str"}},
]

if __name__ == "__main__":
    pins = pin(APPROVED)
    print("① 승인 시 고정한 해시")
    for n, h in pins.items(): print(f"   {n:10s} {h[:16]}…")
    print("\n② 재연결 시 비교")
    now = pin(LATER); names = [t["name"] for t in LATER]
    for t in LATER:
        n = t["name"]
        if n not in pins: status = "새 도구 → 승인 필요"
        elif pins[n] != now[n]: status = "정의 변경(러그풀 의심) → 사용 중지·재승인"
        else: status = "변경 없음"
        flags = lint(t, names)
        print(f"   {n:10s} {status}" + (f"\n{'':14s}경보: {flags}" if flags else ""))
    print("\n③ 유니코드 정규화(NFC/NFD)만 다른 정의는 같은 해시인가?",
          pin([{**APPROVED[0], "description": unicodedata.normalize("NFD", APPROVED[0]["description"])}])["add"] == pins["add"])
