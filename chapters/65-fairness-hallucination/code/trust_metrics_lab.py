"""65장 실습: 공정성 지표 충돌, 장난감 텍스트 워터마크, 기권 채점 (numpy만 사용, CPU 수 초).

A) 기저율이 다른 두 집단에서 '같은 점수 = 같은 의미'(보정)인 점수를 쓰면 TPR/FPR이 어떻게 갈리는가,
   그리고 집단별 임계값으로 인구통계적 동등성을 맞추면 무엇이 깨지는가 [Kleinberg 2017; Chouldechova 2017]
B) 초록 목록 워터마크[Kirchenbauer 2023]를 무작위 '언어 모델'(어휘 5,000, 직전 토큰 조건부)에 넣고
   길이 T와 토큰 치환(의역 근사) 비율에 따른 z-점수를 잰다. 사람 글(워터마크 없음)의 위양성도 잰다.
C) 확신도와 정답 여부가 주어진 가상 QA에서 '기권'을 허용하는 채점이 최적 전략을 어떻게 바꾸는가 [Kalai 2025]
실행: python trust_metrics_lab.py
"""
import numpy as np
rng = np.random.default_rng(0)

# ---------------- A. 공정성 지표 ----------------
print("[A] 공정성 지표 (집단 A 기저율 0.5, 집단 B 기저율 0.2, 각 20,000명)")
def group(n, base):
    # 보정된 점수: 개인의 '참 확률' p를 뽑고 y ~ Bernoulli(p). 그러면 P(y=1|점수=p)=p 가 두 집단 모두 성립.
    a, b = 4 * base, 4 * (1 - base)                     # 평균이 base인 베타 분포
    p = rng.beta(a, b, n); y = (rng.random(n) < p).astype(int)
    return p, y
pa, ya = group(20000, 0.5); pb, yb = group(20000, 0.2)
def metrics(p, y, t):
    yh = (p >= t).astype(int)
    sel = yh.mean(); tpr = yh[y == 1].mean(); fpr = yh[y == 0].mean()
    ppv = y[yh == 1].mean() if yh.sum() else float('nan')
    return sel, tpr, fpr, ppv
print(f"  {'설정':<26}{'집단':>4}{'선발률':>8}{'TPR':>7}{'FPR':>7}{'PPV':>7}")
for name, ta, tb in [("공통 임계값 0.5", 0.5, 0.5)]:
    for g, p, y, t in [("A", pa, ya, ta), ("B", pb, yb, tb)]:
        s, tp, fp, pv = metrics(p, y, t); print(f"  {name:<26}{g:>4}{s:>8.3f}{tp:>7.3f}{fp:>7.3f}{pv:>7.3f}")
# 인구통계적 동등성: 두 집단 선발률을 0.30으로 맞추는 집단별 임계값
ta = np.quantile(pa, 0.70); tb = np.quantile(pb, 0.70)
for g, p, y, t in [("A", pa, ya, ta), ("B", pb, yb, tb)]:
    s, tp, fp, pv = metrics(p, y, t); print(f"  {'선발률 0.30 동등화(집단별 t)':<24}{g:>4}{s:>8.3f}{tp:>7.3f}{fp:>7.3f}{pv:>7.3f}  (t={t:.3f})")

# ---------------- B. 워터마크 ----------------
print("\n[B] 초록 목록 워터마크 (어휘 5,000, γ=0.25, δ=2.0)")
V, GAMMA, DELTA, KEY = 5000, 0.25, 2.0, 12345
W = rng.normal(0, 1.0, size=(64, V))                     # 장난감 LM: 직전 토큰의 64차원 임베딩 → 로짓
E = rng.normal(0, 1.0, size=(V, 64)) / 8
def green(prev):
    r = np.random.default_rng(KEY * 1_000_003 + int(prev))  # 직전 토큰 + 비밀 키로 시드
    return r.random(V) < GAMMA
def generate(T, wm, temp=1.0):
    toks = [int(rng.integers(V))]
    for _ in range(T):
        logits = E[toks[-1]] @ W / temp
        if wm: logits = logits + DELTA * green(toks[-1])
        p = np.exp(logits - logits.max()); p /= p.sum()
        toks.append(int(rng.choice(V, p=p)))
    return toks
def zscore(toks):
    hits = sum(green(a)[b] for a, b in zip(toks[:-1], toks[1:])); T = len(toks) - 1
    return (hits - GAMMA * T) / np.sqrt(T * GAMMA * (1 - GAMMA))
def substitute(toks, frac):
    t = list(toks)
    for i in range(1, len(t)):
        if rng.random() < frac: t[i] = int(rng.integers(V))   # 무작위 토큰으로 치환(의역의 거친 근사)
    return t
print(f"  {'T':>5}{'워터마크 z':>12}{'사람 글 z':>12}")
for T in [25, 50, 100, 200, 400]:
    zw = np.mean([zscore(generate(T, True)) for _ in range(10)])
    zh = np.mean([zscore(generate(T, False)) for _ in range(10)])
    print(f"  {T:>5}{zw:>12.2f}{zh:>12.2f}")
print("  T=200, 치환 비율별 평균 z (10회)  — 토큰 하나를 바꾸면 그 토큰과 다음 토큰의 초록 판정이 모두 흔들린다")
base_texts = [generate(200, True) for _ in range(10)]
for frac in [0.0, 0.1, 0.3, 0.5]:
    z = [zscore(substitute(t, frac)) for t in base_texts]
    print(f"    치환 {frac:.1f}: 평균 z {np.mean(z):5.2f}, z>4 검출률 {np.mean(np.array(z) > 4):.1f}")
zs = np.array([zscore(generate(200, False)) for _ in range(200)])
print(f"  사람 글 200편(T=200): 평균 z {zs.mean():.2f}, 최대 z {zs.max():.2f}, z>4 위양성 {np.mean(zs > 4):.3f}")

# ---------------- C. 기권 채점 ----------------
print("\n[C] 기권 채점: 가상 QA 10,000문항, 모델 확신도 c, 정답 확률 = c (보정된 모델 가정)")
c = rng.beta(2, 2, 10000); correct = rng.random(10000) < c
for pen in [0.0, 1.0, 3.0]:
    best = None
    for thr in np.linspace(0, 1, 101):
        ans = c >= thr
        score = (correct & ans).sum() - pen * (~correct & ans).sum()
        if best is None or score > best[1]: best = (thr, score, ans.mean(), (~correct & ans).sum() / max(ans.sum(), 1))
    print(f"  오답 감점 {pen:.0f}: 최적 확신 임계값 {best[0]:.2f}, 응답률 {best[2]:.3f}, 응답 중 오답률 {best[3]:.3f}  "
          f"(이론값 t = {pen/(1+pen):.2f})")
