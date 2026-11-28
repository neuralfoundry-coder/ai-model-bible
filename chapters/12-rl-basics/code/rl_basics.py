"""12장 실습: (1) FrozenLake 가치 반복 vs Q-learning (2) CartPole 무작위 vs REINFORCE 정책경사.
CPU 에서 2~3분. gymnasium 내장 환경만 사용."""
import time
import numpy as np
import gymnasium as gym
import torch, torch.nn as nn

# ---------- 1. FrozenLake: 모델을 알 때(가치 반복) vs 모를 때(Q-learning) ----------
env = gym.make("FrozenLake-v1", is_slippery=True)
P, nS, nA, gamma = env.unwrapped.P, env.observation_space.n, env.action_space.n, 0.99

V = np.zeros(nS)
for it in range(1000):
    Q_vi = np.array([[sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in P[s][a]) for a in range(nA)] for s in range(nS)])
    V_new = Q_vi.max(1)
    if np.max(np.abs(V_new - V)) < 1e-8: break
    V = V_new
pi_vi = Q_vi.argmax(1)
print(f"[1] FrozenLake 4x4 (미끄러움) — 가치 반복 {it} 회에 수렴, 시작 상태 가치 V(s0) = {V[0]:.3f}")

def evaluate(policy, episodes=2000, seed=123):
    e = gym.make("FrozenLake-v1", is_slippery=True); wins = 0
    for i in range(episodes):
        s, _ = e.reset(seed=seed + i); done = False
        while not done:
            s, r, term, trunc, _ = e.step(int(policy[s])); done = term or trunc
        wins += r
    return wins / episodes

rng = np.random.default_rng(0)
Q = np.zeros((nS, nA)); alpha, eps = 0.1, 1.0
succ = []
for ep in range(20000):
    s, _ = env.reset(seed=ep); done = False
    while not done:
        a = rng.integers(nA) if rng.random() < eps else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
        s2, r, term, trunc, _ = env.step(a); done = term or trunc
        target = r + gamma * Q[s2].max() * (not term)          # TD 목표
        Q[s, a] += alpha * (target - Q[s, a])                  # Q-learning 갱신
        s = s2
    succ.append(r); eps = max(0.05, eps * 0.9997)
    if (ep + 1) in (1000, 5000, 10000, 20000):
        print(f"  Q-learning 에피소드 {ep+1:5d}: 최근 1000회 성공률(탐험 포함) {np.mean(succ[-1000:]):.3f}, ε={eps:.3f}, 탐욕 정책 평가 {evaluate(Q.argmax(1)):.3f}")
print(f"  가치 반복 최적 정책 평가 성공률 {evaluate(pi_vi):.3f} | 무작위 정책 {evaluate(rng.integers(nA, size=nS)):.3f}")
arrows = np.array(list("←↓→↑"))
holes = {5, 7, 11, 12}; goal = 15
grid = lambda pol: "\n".join("    " + " ".join("H" if 4*r+c in holes else ("G" if 4*r+c == goal else arrows[pol[4*r+c]]) for c in range(4)) for r in range(4))
print("  가치 반복 정책:\n" + grid(pi_vi))
print("  Q-learning 정책:\n" + grid(Q.argmax(1)))
print(f"  두 정책이 일치하는 상태 수(구멍·목표 제외): {sum(pi_vi[s] == Q.argmax(1)[s] for s in range(16) if s not in holes and s != goal)}/11")

# ---------- 2. CartPole: REINFORCE (기준선 포함) ----------
torch.manual_seed(0)
env = gym.make("CartPole-v1")
policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 2))
opt = torch.optim.Adam(policy.parameters(), lr=1e-2)

def run_episode(pol=None, seed=None):
    s, _ = env.reset(seed=seed); logps, rewards, done = [], [], False
    while not done:
        if pol is None:
            a = env.action_space.sample()
        else:
            dist = torch.distributions.Categorical(logits=pol(torch.as_tensor(s, dtype=torch.float32)))
            a = dist.sample(); logps.append(dist.log_prob(a)); a = a.item()
        s, r, term, trunc, _ = env.step(a); rewards.append(r); done = term or trunc
    return logps, rewards

env.action_space.seed(0)
rand = [sum(run_episode(None, seed=1000 + i)[1]) for i in range(100)]
print(f"\n[2] CartPole-v1 — 무작위 정책 평균 길이 {np.mean(rand):.1f} (최대 500)")
t0 = time.time(); hist = []
for ep in range(1, 801):
    logps, rewards = run_episode(policy, seed=ep)
    G, ret = 0.0, []
    for r in reversed(rewards):                 # 할인 누적 보상 G_t
        G = r + 0.99 * G; ret.append(G)
    ret = torch.tensor(ret[::-1])
    ret = (ret - ret.mean()) / (ret.std() + 1e-8)  # 기준선(평균) 빼기 + 정규화 → 분산 감소
    loss = -(torch.stack(logps) * ret).sum()       # 정책경사: -Σ log π(a|s)·Â
    opt.zero_grad(); loss.backward(); opt.step()
    hist.append(len(rewards))
    if ep % 100 == 0:
        print(f"  에피소드 {ep:4d}  최근 100회 평균 길이 {np.mean(hist[-100:]):6.1f}  ({time.time()-t0:5.1f}s)")
with torch.no_grad():
    greedy = []
    for i in range(20):
        s, _ = env.reset(seed=5000 + i); done, n = False, 0
        while not done:
            a = policy(torch.as_tensor(s, dtype=torch.float32)).argmax().item()
            s, r, term, trunc, _ = env.step(a); done = term or trunc; n += 1
        greedy.append(n)
print(f"  학습 후 탐욕 정책 20회 평가: 평균 {np.mean(greedy):.1f}, 최소 {min(greedy)}, 최대 {max(greedy)}")
