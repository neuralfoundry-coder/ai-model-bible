"""11장 실습: (1) 베타-이항 켤레 사전분포 A/B 테스트 (2) HMM 순방향·비터비 직접 구현
(3) PyMC 맛보기 — 계층 모델을 MCMC(NUTS)와 변분추론(ADVI)으로 적합."""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)

# ---------- 1. 베타-이항: 사전분포 + 데이터 = 사후분포 ----------
print("[1] A/B 테스트: 버튼 A 클릭 12/200, 버튼 B 클릭 21/210, 사전분포 Beta(1,1)")
a = stats.beta(1 + 12, 1 + 200 - 12)
b = stats.beta(1 + 21, 1 + 210 - 21)
print(f"  A 사후 평균 {a.mean():.4f}, 95% 신용구간 [{a.ppf(.025):.4f}, {a.ppf(.975):.4f}]")
print(f"  B 사후 평균 {b.mean():.4f}, 95% 신용구간 [{b.ppf(.025):.4f}, {b.ppf(.975):.4f}]")
sa, sb = a.rvs(200000, random_state=1), b.rvs(200000, random_state=2)
print(f"  P(B > A | 데이터) = {(sb > sa).mean():.3f},  기대 향상 {np.mean(sb - sa)*100:.2f}%p")
print("  데이터가 10배일 때(120/2000 vs 210/2100):")
a10, b10 = stats.beta(1 + 120, 1 + 1880), stats.beta(1 + 210, 1 + 1890)
print(f"  P(B > A) = {(b10.rvs(200000, random_state=3) > a10.rvs(200000, random_state=4)).mean():.4f}")

# ---------- 2. HMM: 사기 카지노 ----------
# 상태 0=공정 주사위, 1=조작 주사위(6이 1/2)
A = np.array([[0.95, 0.05], [0.10, 0.90]])           # 전이 확률
B = np.array([[1/6]*6, [0.1]*5 + [0.5]])               # 방출 확률
pi0 = np.array([0.5, 0.5])
T = 3000
z = np.zeros(T, int); x = np.zeros(T, int)
z[0] = rng.choice(2, p=pi0)
for t in range(T):
    if t > 0: z[t] = rng.choice(2, p=A[z[t-1]])
    x[t] = rng.choice(6, p=B[z[t]])

def forward(x):                       # 정규화된 순방향 알고리즘 → 필터링 확률, 로그 우도
    alpha = np.zeros((len(x), 2)); ll = 0.0
    a_ = pi0 * B[:, x[0]]
    for t in range(len(x)):
        if t > 0: a_ = (alpha[t-1] @ A) * B[:, x[t]]
        c = a_.sum(); ll += np.log(c); alpha[t] = a_ / c
    return alpha, ll

def backward(x):
    beta = np.ones((len(x), 2))
    for t in range(len(x) - 2, -1, -1):
        b_ = A @ (B[:, x[t+1]] * beta[t+1]); beta[t] = b_ / b_.sum()
    return beta

def viterbi(x):                       # 로그 공간 동적 계획법
    lA, lB = np.log(A), np.log(B)
    d = np.log(pi0) + lB[:, x[0]]; back = np.zeros((len(x), 2), int)
    for t in range(1, len(x)):
        s = d[:, None] + lA; back[t] = s.argmax(0); d = s.max(0) + lB[:, x[t]]
    path = [int(d.argmax())]
    for t in range(len(x) - 1, 0, -1): path.append(back[t, path[-1]])
    return np.array(path[::-1])

alpha, ll = forward(x); beta = backward(x)
post = alpha * beta; post /= post.sum(1, keepdims=True)    # 평활화(posterior) 확률
vit = viterbi(x)
print(f"\n[2] HMM 사기 카지노: 길이 {T}, 실제 조작 구간 비율 {z.mean():.2f}")
print(f"  로그 우도 log p(x) = {ll:.2f}")
print(f"  상태 복원 정확도: 비터비 {(vit == z).mean():.3f} | 사후 확률>0.5 {((post[:, 1] > .5) == z).mean():.3f} | 매 시점 '6이면 조작' 규칙 {((x == 5) == z).mean():.3f}")
s = slice(100, 160)
print("  관측(1~6):", "".join(str(v+1) for v in x[s]))
print("  실제상태 :", "".join("L" if v else "F" for v in z[s]))
print("  비터비   :", "".join("L" if v else "F" for v in vit[s]))

# ---------- 3. PyMC: 계층(부분 풀링) 모델 ----------
import pymc as pm, arviz as az
# 8개 지점의 전환율. 지점마다 방문자 수가 매우 다르다.
n = np.array([12, 25, 40, 80, 150, 300, 600, 1200])
rng3 = np.random.default_rng(7)              # HMM 길이와 무관하게 재현되도록 별도 난수열
true_p = rng3.beta(4, 36, size=8)
k = rng3.binomial(n, true_p)
print(f"\n[3] 계층 모델: 8개 지점, 방문자 {n.tolist()}")
print("  관측 전환율:", np.round(k / n, 3).tolist())
with pm.Model() as model:
    mu = pm.Beta("mu", 2, 2)                     # 전체 평균 전환율
    kappa = pm.Gamma("kappa", 2, 0.05)           # 지점 간 유사도(집중도)
    p = pm.Beta("p", mu * kappa, (1 - mu) * kappa, shape=8)
    pm.Binomial("obs", n=n, p=p, observed=k)
    t0 = time.time()
    idata = pm.sample(1000, tune=1000, chains=2, cores=1, random_seed=0, progressbar=False)
    t_mcmc = time.time() - t0
    t0 = time.time()
    approx = pm.fit(20000, method="advi", random_seed=0, progressbar=False)
    t_vi = time.time() - t0
    vi = approx.sample(2000, random_seed=0)
summ = az.summary(idata, var_names=["mu", "kappa"], kind="stats")
rhat = az.rhat(idata)
print(f"  NUTS {t_mcmc:.1f}s, 발산 {int(idata.sample_stats.diverging.sum())}회, r_hat 최대 {float(max(rhat[v].max() for v in ['mu','kappa','p'])):.3f}")
print(summ.round(3).to_string())
pm_mean = idata.posterior["p"].mean(("chain", "draw")).values
vi_mean = vi.posterior["p"].mean(("chain", "draw")).values
print("  지점별   n   관측     NUTS사후평균  ADVI사후평균  실제")
for i in range(8):
    print(f"   {i}   {n[i]:5d}  {k[i]/n[i]:.3f}    {pm_mean[i]:.3f}        {vi_mean[i]:.3f}        {true_p[i]:.3f}")
mse = lambda e: float(np.mean((e - true_p) ** 2))
print(f"  실제 값과의 MSE: 관측비율 {mse(k/n):.5f} | 계층 NUTS {mse(pm_mean):.5f} | ADVI {mse(vi_mean):.5f}")
print(f"  ADVI {t_vi:.1f}s, mu 사후 표준편차 NUTS {float(idata.posterior['mu'].std()):.4f} vs ADVI {float(vi.posterior['mu'].std()):.4f}")
