"""12장 확장 실습: (A) 손계산 검산, (B) 다중 슬롯머신(bandit) 탐험 전략, (C) 절벽 걷기 SARSA vs Q-learning, (D) 할인율의 효과.
CPU에서 수십 초. 실행: python rl_extensions.py"""
import numpy as np
import gymnasium as gym

# ---------- A. 풀이 예제 검산: 2상태 MDP 가치 반복 ----------
# 상태 0(집), 1(카페). 행동: 0=머문다, 1=이동한다(결정론적).
# 보상: 집에서 머무름 0, 카페에서 머무름 +1, 이동 -0.5 (gamma=0.9)
R = np.array([[0.0, -0.5], [1.0, -0.5]]); NXT = np.array([[0, 1], [1, 0]]); g = 0.9
V = np.zeros(2)
print("[A] 가치 반복 (2상태)")
for k in range(1, 4):
    V = np.max(R + g * V[NXT], axis=1); print(f"  k={k}: V(집)={V[0]:.4f}, V(카페)={V[1]:.4f}")
for _ in range(500): V = np.max(R + g * V[NXT], axis=1)
print(f"  수렴: V(집)={V[0]:.4f}, V(카페)={V[1]:.4f}")
# Q-learning 한 걸음 손계산
Q = 0.5; r = 1.0; maxq = 2.0; a = 0.1
print(f"  Q-learning 1스텝: {Q} + {a}*({r}+{g}*{maxq}-{Q}) = {Q + a*(r + g*maxq - Q):.4f}")

# ---------- B. 10팔 슬롯머신: 탐욕 / ε-탐욕 / UCB ----------
def bandit(strategy, runs=500, steps=1000, k=10, eps=0.1, c=2.0, seed=0):
    rng = np.random.default_rng(seed); avg_r = np.zeros(steps); opt = np.zeros(steps)
    for _ in range(runs):
        q = rng.normal(0, 1, k); best = q.argmax(); Qh = np.zeros(k); N = np.zeros(k)
        for t in range(steps):
            if strategy == "ucb":
                a = int(np.argmax(Qh + c * np.sqrt(np.log(t + 1) / (N + 1e-9)))) if N.min() > 0 else int(N.argmin())
            elif strategy == "eps" and rng.random() < eps: a = int(rng.integers(k))
            else: a = int(np.argmax(Qh))
            rew = rng.normal(q[a], 1); N[a] += 1; Qh[a] += (rew - Qh[a]) / N[a]
            avg_r[t] += rew; opt[t] += (a == best)
    return avg_r / runs, opt / runs
print("\n[B] 10팔 슬롯머신, 500회 평균 (마지막 100스텝)")
for name, s in [("탐욕(ε=0)", "greedy"), ("ε-탐욕(ε=0.1)", "eps"), ("UCB(c=2)", "ucb")]:
    r_, o_ = bandit(s)
    print(f"  {name:12s} 평균 보상 {r_[-100:].mean():.3f}  최적 팔 선택률 {o_[-100:].mean()*100:.1f}%")

# ---------- C. 절벽 걷기: SARSA vs Q-learning ----------
def cliff(algo, episodes=500, alpha=0.5, eps=0.1, seed=0):
    env = gym.make("CliffWalking-v1"); rng = np.random.default_rng(seed)
    Q = np.zeros((48, 4)); rets = []
    pick = lambda s: int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
    for ep in range(episodes):
        s, _ = env.reset(seed=seed + ep); a = pick(s); G = 0; done = False
        while not done:
            s2, r, term, trunc, _ = env.step(a); G += r; done = term or trunc
            a2 = pick(s2)
            target = r if term else r + (Q[s2, a2] if algo == "sarsa" else Q[s2].max())
            Q[s, a] += alpha * (target - Q[s, a]); s, a = s2, a2
        rets.append(G)
    # 탐욕 경로 길이와 가장 아랫줄(절벽 옆) 칸 수
    s, _ = env.reset(seed=999); path = [s]
    for _ in range(100):
        s, r, term, trunc, _ = env.step(int(np.argmax(Q[s]))); path.append(s)
        if term: break
    return np.mean(rets[-100:]), len(path) - 1, sum(1 for p in path if 24 <= p <= 35), min(p // 12 for p in path)
print("\n[C] 절벽 걷기(4x12), ε=0.1 고정, 5개 시드")
for algo in ["sarsa", "qlearn"]:
    res = [cliff(algo, seed=sd) for sd in range(5)]
    m = np.array(res)
    print(f"  {algo:6s} 학습 중 에피소드 보상(마지막100) {m[:,0].mean():7.1f} ± {m[:,0].std():.1f} | 탐욕 경로 길이 {m[:,1].astype(int).tolist()} | 절벽 바로 윗줄(3행) 칸 수 {m[:,2].astype(int).tolist()} | 경로가 오른 가장 높은 행 {(m[:,3]+1).astype(int).tolist()}")

# ---------- D. 할인율 γ와 FrozenLake 최적 정책 ----------
env = gym.make("FrozenLake-v1", is_slippery=True).unwrapped; P = env.P
def vi(gamma):
    V = np.zeros(16)
    for _ in range(2000):
        Qm = np.array([[sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in P[s][a]) for a in range(4)] for s in range(16)])
        V = Qm.max(1)
    return V, Qm.argmax(1)
def success(pol, n=3000, seed=7):
    e = gym.make("FrozenLake-v1", is_slippery=True); w = 0; steps = []
    for i in range(n):
        s, _ = e.reset(seed=seed + i); done = False; t = 0
        while not done:
            s, r, term, trunc, _ = e.step(int(pol[s])); done = term or trunc; t += 1
        w += r; steps.append(t)
    return w / n, np.mean(steps)
print("\n[D] 할인율 γ에 따른 FrozenLake 최적 정책 (3000판)")
arrow = "←↓→↑"
for gamma in [0.5, 0.9, 0.99]:
    V, pol = vi(gamma); sr, st = success(pol)
    print(f"  γ={gamma:<4} V(시작)={V[0]:.4f} 시작칸 행동 {arrow[pol[0]]} 성공률 {sr*100:.1f}% 평균 스텝 {st:.1f}")
