"""11장 확장 실습 (numpy/scipy만 사용, CPU 수 초)
[A] 스프링클러 네트워크 열거 추론(해명 효과)  [B] 의료 검사 베이즈 갱신
[C] HMM 순방향 손계산 검증  [D] 메트로폴리스 직접 구현  [E] 깁스 샘플링과 상관
[F] 1차원 GMM의 EM  [G] KL 방향: 정방향 vs 역방향"""
import itertools
import numpy as np
from scipy import stats

# ---------- [A] 스프링클러 네트워크: 모든 경우를 나열하는 정확 추론 ----------
pC = 0.5
pS = {1: 0.1, 0: 0.5}                     # P(S=1 | C)
pR = {1: 0.8, 0: 0.2}                     # P(R=1 | C)
pW = {(1, 1): 0.99, (1, 0): 0.9, (0, 1): 0.9, (0, 0): 0.0}   # P(W=1 | S,R)
def joint(c, s, r, w):
    p = pC if c else 1 - pC
    p *= pS[c] if s else 1 - pS[c]
    p *= pR[c] if r else 1 - pR[c]
    p *= pW[(s, r)] if w else 1 - pW[(s, r)]
    return p
def prob(query, given):
    num = den = 0.0
    for c, s, r, w in itertools.product([0, 1], repeat=4):
        v = dict(C=c, S=s, R=r, W=w)
        if all(v[k] == x for k, x in given.items()):
            p = joint(c, s, r, w); den += p
            if all(v[k] == x for k, x in query.items()): num += p
    return num / den
print("[A] 스프링클러 네트워크 열거 추론")
print(f"  P(R=1) = {prob(dict(R=1), {}):.4f},  P(S=1) = {prob(dict(S=1), {}):.4f}")
print(f"  P(R=1 | W=1) = {prob(dict(R=1), dict(W=1)):.4f},  P(S=1 | W=1) = {prob(dict(S=1), dict(W=1)):.4f}")
print(f"  P(R=1 | W=1, S=1) = {prob(dict(R=1), dict(W=1, S=1)):.4f}   <- 해명 효과")
print(f"  P(S=1 | W=1, R=1) = {prob(dict(S=1), dict(W=1, R=1)):.4f}")
print(f"  P(W=1) = {prob(dict(W=1), {}):.4f}")
print(f"  독립성 확인: P(S=1|R=1) = {prob(dict(S=1), dict(R=1)):.4f} vs P(S=1|R=1,C=1) = {prob(dict(S=1), dict(R=1, C=1)):.4f} = P(S=1|C=1)")

# ---------- [B] 의료 검사 ----------
print("\n[B] 유병률 1%, 민감도 90%, 특이도 95%")
prior = 0.01
for i in range(1, 4):
    post = prior * 0.9 / (prior * 0.9 + (1 - prior) * 0.05)
    print(f"  양성 {i}회 후 P(병) = {post:.4f}")
    prior = post

# ---------- [C] HMM 순방향 손계산 ----------
A = np.array([[0.95, 0.05], [0.10, 0.90]])
B = np.array([[1/6]*6, [0.1]*5 + [0.5]])
pi0 = np.array([0.5, 0.5])
obs = [5, 5, 0]                            # 눈 6, 6, 1 (0-기반 인덱스)
print("\n[C] 관측 6,6,1에 대한 순방향 변수 alpha_t = [공정, 조작] (정규화 전)")
a = pi0 * B[:, obs[0]]
for t, o in enumerate(obs):
    if t > 0: a = (a @ A) * B[:, o]
    print(f"  t={t+1} 눈 {o+1}: alpha = [{a[0]:.6f}, {a[1]:.6f}]  P(조작|x_1:t) = {a[1]/a.sum():.4f}")
print(f"  p(x_1:3) = {a.sum():.6f}  (나열 확인: {sum(pi0[z[0]]*B[z[0],obs[0]]*A[z[0],z[1]]*B[z[1],obs[1]]*A[z[1],z[2]]*B[z[2],obs[2]] for z in itertools.product([0,1],repeat=3)):.6f})")

# ---------- [D] 메트로폴리스 ----------
print("\n[D] 메트로폴리스: 클릭 12/200, 사전 Beta(1,1) -> 정답 사후 Beta(13,189)")
exact = stats.beta(13, 189)
def logpost(t):
    return -np.inf if not 0 < t < 1 else 12*np.log(t) + 188*np.log(1-t)
for step in [0.002, 0.02, 0.2]:
    rng = np.random.default_rng(0)
    t, lp, acc, xs = 0.5, logpost(0.5), 0, []
    for i in range(20000):
        c = t + step * rng.standard_normal(); lc = logpost(c)
        if np.log(rng.random()) < lc - lp: t, lp = c, lc; acc += 1
        xs.append(t)
    xs = np.array(xs[2000:])
    print(f"  보폭 {step:<5}: 수락률 {acc/20000:.2f}, 평균 {xs.mean():.4f}, 표준편차 {xs.std():.4f}")
print(f"  정답       : 평균 {exact.mean():.4f}, 표준편차 {exact.std():.4f}")

# ---------- [E] 깁스 샘플링 ----------
def ess(x):
    x = x - x.mean(); n = len(x)
    ac = np.correlate(x, x, "full")[n-1:] / (x.var() * n)
    s = 0.0
    for k in range(1, n):
        if ac[k] < 0.05: break
        s += ac[k]
    return n / (1 + 2 * s)
print("\n[E] 깁스 샘플링: 2변량 정규분포, 5000회")
for rho in [0.0, 0.9, 0.99]:
    rng = np.random.default_rng(1); x = y = 0.0; xs = []
    sd = np.sqrt(1 - rho**2)
    for i in range(5000):
        x = rho * y + sd * rng.standard_normal()
        y = rho * x + sd * rng.standard_normal()
        xs.append(x)
    xs = np.array(xs)
    print(f"  rho={rho:<4}: x 평균 {xs.mean():+.3f}, 분산 {xs.var():.3f}, 유효 표본 수 약 {ess(xs):.0f}")

# ---------- [F] EM ----------
print("\n[F] 1차원 2성분 GMM의 EM (참값: 가중치 0.3/0.7, 평균 -2/3, 표준편차 1/1.5)")
rng = np.random.default_rng(2)
data = np.concatenate([rng.normal(-2, 1, 300), rng.normal(3, 1.5, 700)])
w, m, s = np.array([0.5, 0.5]), np.array([-0.5, 0.5]), np.array([1.0, 1.0])
for it in range(1, 31):
    dens = w * stats.norm.pdf(data[:, None], m, s)
    ll = np.log(dens.sum(1)).sum()
    r = dens / dens.sum(1, keepdims=True)              # E단계: 책임도
    nk = r.sum(0)                                      # M단계
    w = nk / len(data); m = (r * data[:, None]).sum(0) / nk
    s = np.sqrt((r * (data[:, None] - m) ** 2).sum(0) / nk)
    if it in (1, 2, 3, 5, 10, 30):
        print(f"  반복 {it:2d}: 로그우도 {ll:9.2f}  w={np.round(w,3)}  mu={np.round(m,3)}  sd={np.round(s,3)}")

# ---------- [G] KL 방향 ----------
print("\n[G] 쌍봉 분포 p = 0.5 N(-2,0.6²) + 0.5 N(2,0.6²) 를 정규분포 q 하나로 근사")
g = np.linspace(-8, 8, 4001); dx = g[1] - g[0]
p = 0.5 * stats.norm.pdf(g, -2, 0.6) + 0.5 * stats.norm.pdf(g, 2, 0.6)
def kl(a, b): return np.sum(a * (np.log(a + 1e-300) - np.log(b + 1e-300))) * dx
best = min(((kl(stats.norm.pdf(g, mu, sd), p), mu, sd)
            for mu in np.arange(-3, 3.01, 0.05) for sd in np.arange(0.2, 3.01, 0.05)))
mf, sf = np.sum(g * p) * dx, np.sqrt(np.sum((g ** 2) * p) * dx)
print(f"  정방향 KL(p||q) 최소 = 모멘트 일치: mu={mf:.2f}, sd={sf:.2f}, KL={kl(p, stats.norm.pdf(g, mf, sf)):.3f}")
print(f"  역방향 KL(q||p) 최소(격자 탐색): mu={best[1]:.2f}, sd={best[2]:.2f}, KL={best[0]:.3f}")
