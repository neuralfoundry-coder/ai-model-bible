"""41장 보조 실습 2: LLM 없이 추론 RL의 핵심 수식을 손으로 확인하는 장난감 실험 (CPU 수 초).
 (A) GRPO 어드밴티지 손계산과 '신호 없는 그룹'
 (B) 자기 일관성(다수결)과 best-of-N(검증기): 표본 수 N에 따른 정답률
 (C) pass@1 vs pass@k: 정책을 '날카롭게' 만들면 pass@1은 오르고 큰 k의 pass@k는 떨어질 수 있다
실행: python reasoning_toy.py
"""
import math, random, statistics as st
random.seed(0)

# (A) GRPO 어드밴티지
print("(A) GRPO 어드밴티지 (모집단 표준편차 사용)")
for r in ([1, 0, 0, 1, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1], [1.0, 0.5, 0, 0, 1.2, 0.2, 0, 0.5]):
    mu, sd = st.mean(r), st.pstdev(r)
    A = [(x - mu) / sd if sd > 0 else 0.0 for x in r]
    print(f"  보상 {r}\n    평균 {mu:.3f}, 표준편차 {sd:.3f} → A = {[round(a, 2) for a in A]}")
    rloo = [x - (sum(r) - x) / (len(r) - 1) for x in r]
    print(f"    (비교) RLOO 기준선 r_i - 나머지 평균 = {[round(a, 2) for a in rloo]}")

# (B) 다수결 vs 검증기 best-of-N
def majority(p, N, wrong_kinds=5, trials=20000):
    win = 0
    for _ in range(trials):
        votes = {}
        for _ in range(N):
            a = "ok" if random.random() < p else f"w{random.randrange(wrong_kinds)}"
            votes[a] = votes.get(a, 0) + 1
        best = max(votes.values())
        tops = [k for k, v in votes.items() if v == best]
        win += random.choice(tops) == "ok"
    return win / trials
print("(B) 한 번 정답률 p=0.35, 오답은 5종류로 흩어짐")
print("   N   다수결   완벽한 검증기(1-(1-p)^N)")
for N in (1, 3, 5, 9, 17, 33):
    print(f"  {N:3d}   {majority(0.35, N):.3f}    {1 - (1 - 0.35) ** N:.3f}")

# (C) pass@k: 문제 10개, 문제별 정답 확률
def pass_at_k(ps, k): return sum(1 - (1 - p) ** k for p in ps) / len(ps)
base = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01]
# RL 후: 이미 어느 정도 풀던 문제는 확실히 풀고, 드물게 풀던 문제는 탐색이 줄어 더 못 푼다(가정)
rl = [min(0.98, p * 1.6) if p >= 0.2 else p * 0.3 for p in base]
print("(C) 문제 10개의 pass@k — 베이스 vs '날카로워진' RL 정책(가정한 확률)")
for k in (1, 4, 16, 64, 256):
    print(f"  k={k:3d}  베이스 {pass_at_k(base, k):.3f}   RL {pass_at_k(rl, k):.3f}")
