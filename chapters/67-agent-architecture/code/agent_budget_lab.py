"""67장 확장 실습: 에이전트 루프의 산수 — 신뢰성, 컨텍스트 증가, 비용 (외부 API 없음)

① 단계별 성공률 p, 단계 수 n일 때 전체 성공률 p^n 과, 단계마다 검증 후 1회 재시도하면 어떻게 바뀌는지.
② 매 단계 관찰이 컨텍스트에 누적될 때 단계별 입력 토큰과 누적 토큰(= 비용)이 어떻게 자라는지,
   관찰 길이 제한·요약(compaction)·프롬프트 캐싱을 넣었을 때와 비교.
③ pass@k 와 pass^k (k번 모두 성공) 의 차이.
숫자는 모두 가정이며 계산 과정만 보여 준다.
"""
from math import comb

print("① 전체 성공률: p^n  vs  단계 검증 + 1회 재시도: (p + (1-p)·q·p)^n")
q = 0.9   # 실패를 검증이 잡아낼 확률(검증기 재현율)
for p in (0.95, 0.98, 0.99):
    row = []
    for n in (10, 20, 50):
        plain = p ** n
        # 실패를 검증이 잡으면 한 번 더 시도: 단계 성공 = p + (1-p)·q·p
        retry = (p + (1 - p) * q * p) ** n
        row.append(f"n={n:>2}: {plain:.3f}→{retry:.3f}")
    print(f"p={p}  " + "   ".join(row))

print("\n② 컨텍스트 누적과 비용 (시스템+도구 정의 3,000 토큰, 단계당 생성 150 토큰)")
SYS, GEN = 3000, 150
def run(n_steps, obs, cap=None, compact_every=None, keep=2000, cache_ratio=0.0):
    ctx, total_in, cached = SYS, 0, 0
    for s in range(1, n_steps + 1):
        total_in += ctx
        cached += int(ctx * cache_ratio) if s > 1 else 0
        o = min(obs, cap) if cap else obs
        ctx += GEN + o
        if compact_every and s % compact_every == 0:
            ctx = SYS + keep                       # 오래된 기록을 keep 토큰 요약으로 교체
    return ctx, total_in, cached
cfgs = [("기본(관찰 2,000)", dict(obs=2000)),
        ("관찰 500토큰 제한", dict(obs=2000, cap=500)),
        ("10단계마다 요약", dict(obs=2000, compact_every=10)),
        ("제한+요약", dict(obs=2000, cap=500, compact_every=10)),
        ("기본+캐싱(접두 90% 재사용)", dict(obs=2000, cache_ratio=0.9))]
print(f"{'구성':26s} {'마지막 컨텍스트':>12s} {'누적 입력 토큰':>14s} {'캐시 적중 토큰':>14s}")
for name, kw in cfgs:
    c, t, h = run(30, **kw)
    print(f"{name:26s} {c:>12,d} {t:>14,d} {h:>14,d}")

print("\n③ pass@k 와 pass^k (과제별 성공률 0.7, k번 시도)")
p = 0.7
for k in (1, 3, 5, 8):
    print(f"k={k}: pass@k={1-(1-p)**k:.3f}   pass^k={p**k:.3f}")
