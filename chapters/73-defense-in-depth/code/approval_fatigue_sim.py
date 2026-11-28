"""73장 확장 실습: 승인 피로 시뮬레이션 (교육용, 합성 데이터)

하루 동안 에이전트가 제안하는 도구 호출 흐름을 만들고, 승인 정책별로
(1) 사람이 받는 승인 요청 수, (2) 위험 호출이 '건성 승인'으로 통과하는 기대 건수를 비교한다.
사람의 주의력 모델: 그날 받은 n번째 요청을 꼼꼼히 볼 확률 = max(floor, exp(-n/tau)).
꼼꼼히 보면 위험 호출을 거절하고, 건성으로 보면 승인해 버린다고 가정한다.
"""
import math, random

random.seed(7)
KINDS = [  # (종류, 하루 발생 수, 위험 여부 확률)
    ("read", 400, 0.0), ("write_ws", 120, 0.0), ("run_tests", 60, 0.0),
    ("egress_allowlisted", 30, 0.02), ("egress_new_domain", 6, 0.5), ("send_external", 4, 0.5), ("destroy", 2, 0.5),
]
TAU, FLOOR = 15.0, 0.05

def day_stream():
    s = []
    for kind, n, p in KINDS:
        s += [(kind, random.random() < p) for _ in range(n)]
    random.shuffle(s); return s

POLICIES = {
    "모두 승인 요청": lambda k: "ask",
    "쓰기 이상 승인": lambda k: "allow" if k == "read" else "ask",
    "위험 기반(외부·파괴만)": lambda k: "ask" if k in ("egress_new_domain", "send_external", "destroy") else "allow",
    "위험 기반 + 파괴 금지": lambda k: "deny" if k == "destroy" else ("ask" if k in ("egress_new_domain", "send_external") else "allow"),
}

def simulate(policy, days=2000):
    asks = slipped = auto_risky = 0
    for _ in range(days):
        n = 0
        for kind, risky in day_stream():
            d = policy(kind)
            if d == "allow":
                auto_risky += risky
            elif d == "ask":
                n += 1; asks += 1
                careful = random.random() < max(FLOOR, math.exp(-n / TAU))
                if risky and not careful: slipped += 1
    return asks / days, slipped / days, auto_risky / days

if __name__ == "__main__":
    print(f"{'정책':22s} {'승인요청/일':>10s} {'건성통과 위험/일':>14s} {'자동통과 위험/일':>14s} {'합계':>6s}")
    for name, pol in POLICIES.items():
        a, s, r = simulate(pol)
        print(f"{name:22s} {a:>10.1f} {s:>14.2f} {r:>14.2f} {s + r:>6.2f}")
