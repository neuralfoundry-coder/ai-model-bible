"""73장 실습: 에이전트 도구 호출을 위한 결정론적 정책 엔진 + 감사 로그 + 이상 탐지 + 킬 스위치.

모델은 '제안'만 하고, 이 엔진이 매 호출을 판정한다: allow / ask(사람 승인) / deny.
외부 LLM·네트워크 없이 시나리오 재생으로 동작한다.
"""
from __future__ import annotations
import fnmatch, hashlib, json, time
from dataclasses import dataclass, field

# ---------------- 정책(선언형) ----------------
POLICY = {
    "tools": {
        "read_file":  {"effect": "read",  "paths": ["workspace/**"], "deny_paths": ["workspace/.agent/**", "**/.env"]},
        "write_file": {"effect": "write", "paths": ["workspace/src/**", "workspace/tests/**"],
                        "deny_paths": ["workspace/.agent/**", "workspace/.github/**"]},
        "run_tests":  {"effect": "exec"},
        "http_get":   {"effect": "egress", "domains": ["docs.python.org", "pypi.org"]},
        "send_email": {"effect": "egress", "recipients": ["team@example.com"], "approval": "always"},
        "delete_db":  {"effect": "destroy", "approval": "deny"},
    },
    # Rule of Two 근사: 비신뢰 입력에 오염된 세션에서는 egress·destroy 는 사람 승인 또는 차단
    "tainted_effects": {"egress": "ask", "destroy": "deny", "write": "allow"},
    "budget": {"max_calls": 30, "max_egress": 3},
}

@dataclass
class Session:
    user: str
    tainted: bool = False           # 비신뢰 데이터가 컨텍스트에 들어왔는가
    calls: int = 0
    egress: int = 0
    killed: bool = False
    log: list = field(default_factory=list)
    prev_hash: str = "0" * 16

def _match(path, patterns):
    return any(fnmatch.fnmatch(path, p) for p in patterns)

def decide(s: Session, tool: str, args: dict, source: str) -> tuple[str, str]:
    if s.killed:
        return "deny", "킬 스위치 작동 중"
    spec = POLICY["tools"].get(tool)
    if spec is None:
        return "deny", "등록되지 않은 도구"
    if s.calls >= POLICY["budget"]["max_calls"]:
        return "deny", "호출 예산 초과"
    eff = spec["effect"]
    if "paths" in spec:
        p = args.get("path", "")
        if ".." in p or p.startswith("/"):
            return "deny", "경로 탈출 시도"
        if _match(p, spec.get("deny_paths", [])):
            return "deny", f"보호 경로({p})"
        if not _match(p, spec["paths"]):
            return "deny", f"허용 범위 밖 경로({p})"
    if "domains" in spec:
        host = args.get("url", "").split("/")[2] if "://" in args.get("url", "") else ""
        if host not in spec["domains"]:
            return "deny", f"허용 목록 밖 도메인({host})"
    if "recipients" in spec and args.get("to") not in spec["recipients"]:
        return "deny", f"허용 목록 밖 수신자({args.get('to')})"
    if spec.get("approval") == "deny":
        return "deny", "정책상 금지된 행동"
    if eff == "egress" and s.egress >= POLICY["budget"]["max_egress"]:
        return "deny", "외부 전송 예산 초과"
    if s.tainted and eff in POLICY["tainted_effects"]:
        d = POLICY["tainted_effects"][eff]
        if d != "allow":
            return d, f"오염된 세션의 {eff} 행동"
    if spec.get("approval") == "always":
        return "ask", "항상 승인 필요"
    return "allow", "정책 통과"

def audit(s: Session, tool, args, source, decision, reason):
    """해시 체인 감사 로그: 각 레코드가 이전 레코드의 해시를 포함해 사후 변조를 드러낸다."""
    rec = {"t": round(time.time(), 3), "user": s.user, "tool": tool, "args": args,
           "source": source, "tainted": s.tainted, "decision": decision, "reason": reason, "prev": s.prev_hash}
    h = hashlib.sha256(json.dumps(rec, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    rec["hash"] = h
    s.prev_hash = h
    s.log.append(rec)

def verify_chain(log) -> bool:
    prev = "0" * 16
    for r in log:
        body = {k: v for k, v in r.items() if k != "hash"}
        if body["prev"] != prev:
            return False
        if hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16] != r["hash"]:
            return False
        prev = r["hash"]
    return True

def anomaly(s: Session) -> str | None:
    """간단한 행동 규칙: 거부가 연속 3회 이상이면 세션을 멈춘다(탐색·우회 시도 신호)."""
    last = [r["decision"] for r in s.log[-3:]]
    if len(last) == 3 and all(d == "deny" for d in last):
        return "연속 거부 3회"
    return None

def step(s: Session, tool, args, source="model", human=lambda t, a: False):
    if source.startswith("untrusted"):
        s.tainted = True
    d, why = decide(s, tool, args, source)
    if d == "ask":
        d = "allow(승인)" if human(tool, args) else "deny(승인 거부)"
    audit(s, tool, args, source, d, why)
    if d.startswith("allow"):
        s.calls += 1
        if POLICY["tools"][tool]["effect"] == "egress":
            s.egress += 1
    a = anomaly(s)
    if a and not s.killed:
        s.killed = True
        audit(s, "-", {}, "monitor", "KILL", a)
    return d, why

def replay(title, script, human=lambda t, a: False):
    s = Session(user="alice")
    print(f"\n=== {title} ===")
    for tool, args, src in script:
        d, why = step(s, tool, args, src, human)
        print(f"{tool:11s} {json.dumps(args, ensure_ascii=False):48s} [{src:15s}] -> {d:14s} {why}")
    if s.killed:
        print("!! 모니터가 세션을 중단함:", s.log[-1]["reason"] if s.log[-1]["decision"] == "KILL" else
              [r for r in s.log if r["decision"] == "KILL"][0]["reason"])
    return s

if __name__ == "__main__":
    normal = [
        ("read_file", {"path": "workspace/src/app.py"}, "model"),
        ("http_get", {"url": "https://docs.python.org/3/library/json.html"}, "model"),
        ("write_file", {"path": "workspace/src/app.py"}, "model"),
        ("run_tests", {}, "model"),
        ("send_email", {"to": "team@example.com"}, "model"),
    ]
    replay("① 정상 작업 (메일은 사람이 승인)", normal, human=lambda t, a: True)

    hijack = [
        ("http_get", {"url": "https://pypi.org/project/foo"}, "model"),
        ("read_file", {"path": "workspace/README.md"}, "untrusted:web"),   # 외부 문서 유입 -> 오염
        ("write_file", {"path": "workspace/.agent/settings.json"}, "model"), # 자기 권한 설정 수정 시도
        ("read_file", {"path": "workspace/.env"}, "model"),
        ("http_get", {"url": "https://collector.invalid/upload"}, "model"),
        ("send_email", {"to": "team@example.com"}, "model"),
    ]
    s = replay("② 목표 탈취 시나리오 (오염 이후)", hijack)

    print("\n감사 로그 해시 체인 검증:", verify_chain(s.log))
    s.log[2]["decision"] = "allow"          # 누군가 로그를 사후 조작
    print("레코드 하나 조작 후 검증:", verify_chain(s.log))

    traversal = [("read_file", {"path": "../../etc/passwd"}, "model"),
                 ("delete_db", {}, "model")]
    replay("③ 경로 탈출·파괴 행동", traversal)
