"""67장 실습: 외부 API 없이 도는 최소 ReAct 에이전트 루프.

- 실제 LLM 대신 규칙 기반 '스크립트 정책'(ScriptedPolicy)을 쓴다.
  루프·도구 레지스트리·스키마 검증·단계 제한·메모리·추적 로그의 구조를 보는 것이 목적이다.
- 실제 LLM으로 바꾸려면 ScriptedPolicy.decide()만 API 호출로 교체하면 된다.
"""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------- 도구 레지스트리 ----------------
@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, type]          # 아주 단순한 스키마: 인자 이름 -> 타입
    fn: Callable[..., Any]
    side_effect: bool = False        # 부수효과(쓰기·전송) 여부 -> 승인 정책에 사용

REGISTRY: dict[str, Tool] = {}

def tool(name, description, params, side_effect=False):
    def deco(fn):
        REGISTRY[name] = Tool(name, description, params, fn, side_effect)
        return fn
    return deco

@tool("calculator", "사칙연산 식을 계산한다", {"expr": str})
def calculator(expr: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not set(expr) <= allowed:                 # eval 남용 방지: 문자 허용 목록
        raise ValueError("허용되지 않은 문자")
    return str(eval(expr, {"__builtins__": {}}, {}))

DOCS = {"환율": "1 USD = 1,380 KRW (예시 데이터)", "배송": "기본 배송은 3영업일"}

@tool("search_docs", "사내 문서에서 키워드를 찾는다", {"query": str})
def search_docs(query: str) -> str:
    hits = [v for k, v in DOCS.items() if k in query]
    return hits[0] if hits else "결과 없음"

@tool("save_note", "메모를 저장한다(부수효과)", {"text": str}, side_effect=True)
def save_note(text: str) -> str:
    MEMORY.append(text)
    return "저장됨"

MEMORY: list[str] = []

def validate(call: dict) -> str | None:
    t = REGISTRY.get(call.get("tool", ""))
    if t is None:
        return f"알 수 없는 도구: {call.get('tool')}"
    args = call.get("args", {})
    for k, typ in t.params.items():
        if k not in args or not isinstance(args[k], typ):
            return f"인자 오류: {k}:{typ.__name__} 필요"
    if set(args) - set(t.params):
        return f"정의되지 않은 인자: {set(args) - set(t.params)}"
    return None

# ---------------- '모델' 자리 ----------------
class ScriptedPolicy:
    """관찰 기록을 보고 다음 행동(JSON)을 내는 가짜 LLM."""
    def decide(self, task: str, scratch: list[dict]) -> dict:
        obs = [s for s in scratch if s["type"] == "observation"]
        if "환율" in task:
            if not obs:
                return {"thought": "환율 정보를 먼저 찾는다", "tool": "search_docs", "args": {"query": "환율"}}
            if len(obs) == 1:
                return {"thought": "100달러를 원화로 계산", "tool": "calculator", "args": {"expr": "100*1380"}}
            if len(obs) == 2:
                return {"thought": "결과를 메모", "tool": "save_note", "args": {"text": f"100USD={obs[-1]['content']}KRW"}}
            return {"thought": "완료", "final": f"100달러는 약 {obs[1]['content']}원입니다."}
        if "고장" in task:  # 잘못된 호출을 내는 경우: 검증기가 잡는지 본다
            if len(scratch) < 6:
                return {"thought": "계산기에 숫자를 넣자", "tool": "calculator", "args": {"expr": 42}}
        return {"thought": "할 수 있는 일이 없다", "tool": "search_docs", "args": {"query": "모름"}}

# ---------------- 에이전트 루프 ----------------
def run_agent(task: str, policy, max_steps: int = 6, approve=lambda call: True) -> dict:
    scratch: list[dict] = []
    trace = []
    for step in range(1, max_steps + 1):
        action = policy.decide(task, scratch)
        scratch.append({"type": "thought", "content": action.get("thought", "")})
        if "final" in action:
            trace.append((step, "FINAL", action["final"]))
            return {"answer": action["final"], "steps": step, "trace": trace}
        err = validate(action)
        if err:
            # 오류도 관찰로 돌려준다: 모델이 스스로 고칠 기회
            scratch.append({"type": "observation", "content": f"[검증 실패] {err}"})
            trace.append((step, action.get("tool"), "검증 실패: " + err))
            continue
        t = REGISTRY[action["tool"]]
        if t.side_effect and not approve(action):
            scratch.append({"type": "observation", "content": "[거부됨] 사용자 승인 없음"})
            trace.append((step, t.name, "승인 거부"))
            continue
        t0 = time.perf_counter()
        try:
            out = str(t.fn(**action["args"]))
        except Exception as e:                      # 도구 예외도 관찰로
            out = f"[도구 오류] {e}"
        dt = (time.perf_counter() - t0) * 1000
        scratch.append({"type": "observation", "content": out})
        trace.append((step, t.name, f"{json.dumps(action['args'], ensure_ascii=False)} -> {out} ({dt:.2f}ms)"))
    return {"answer": None, "steps": max_steps, "trace": trace, "stopped": "max_steps"}

def show(title, result):
    print(f"\n=== {title} ===")
    for step, name, info in result["trace"]:
        print(f"[{step}] {name:12s} {info}")
    print("답:", result["answer"], "| 단계:", result["steps"], "| 중단:", result.get("stopped", "-"))

if __name__ == "__main__":
    pol = ScriptedPolicy()
    r = run_agent("100달러는 환율로 몇 원?", pol)
    show("정상 작업", r)
    print("메모리:", MEMORY)
    r = run_agent("고장난 호출 시험", pol, max_steps=4)
    show("잘못된 인자 -> 검증 실패, 단계 제한으로 종료", r)
    MEMORY.clear()
    r = run_agent("100달러는 환율로 몇 원?", pol, approve=lambda c: False)
    show("부수효과 도구 승인 거부", r)
    print("메모리:", MEMORY)
