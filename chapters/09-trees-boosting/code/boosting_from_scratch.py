"""9장 확장 실습: 그래디언트 부스팅 직접 구현, 숲 크기·OOB, 단조 제약, 외삽 한계."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              ExtraTreesClassifier, HistGradientBoostingRegressor)
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

rng = np.random.default_rng(0)

# [A] 손으로 따라가는 4점 예제: 제곱오차 부스팅 2라운드
print("[A] 4점 손계산 예제 (깊이 1, 학습률 0.5)")
X4 = np.array([[1.0], [2.0], [3.0], [4.0]]); y4 = np.array([1.0, 2.0, 6.0, 7.0])
F = np.full(4, y4.mean()); print("  F0 =", F)
for m in (1, 2):
    r = y4 - F
    t = DecisionTreeRegressor(max_depth=1).fit(X4, r)
    F = F + 0.5 * t.predict(X4)
    print(f"  round {m}: 잔차 {r}, 분할 x<={t.tree_.threshold[0]:.1f}, F = {F}, MSE {np.mean((y4-F)**2):.3f}")

# [B] 직접 구현 vs sklearn
print("\n[B] 직접 구현한 부스팅 vs sklearn (sin 회귀, n=600)")
X = rng.uniform(0, 6, (600, 1)); y = np.sin(X[:, 0]) * 2 + 0.3 * rng.standard_normal(600)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
F_tr = np.full(len(ytr), ytr.mean()); F_te = np.full(len(yte), ytr.mean())
for m in range(1, 201):
    t = DecisionTreeRegressor(max_depth=3, random_state=0).fit(Xtr, ytr - F_tr)
    F_tr += 0.1 * t.predict(Xtr); F_te += 0.1 * t.predict(Xte)
    if m in (1, 10, 50, 200):
        print(f"  scratch M={m:3d}  test MSE {mean_squared_error(yte, F_te):.4f}")
sk = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=0).fit(Xtr, ytr)
print(f"  sklearn M=200  test MSE {mean_squared_error(yte, sk.predict(Xte)):.4f}  (잡음 분산 0.09)")

# [C] 숲 크기와 OOB, RF vs ExtraTrees
print("\n[C] 트리 수에 따른 OOB 정확도")
Xc, yc = make_classification(n_samples=3000, n_features=20, n_informative=6, flip_y=0.05, random_state=1)
for n in (1, 5, 25, 100, 400):
    rf = RandomForestClassifier(n_estimators=n, oob_score=n >= 25, random_state=0, n_jobs=4)
    et = ExtraTreesClassifier(n_estimators=n, bootstrap=True, oob_score=n >= 25, random_state=0, n_jobs=4)
    rf.fit(Xc, yc); et.fit(Xc, yc)
    if n >= 25:
        print(f"  trees={n:3d}  RF OOB {rf.oob_score_:.4f}   ExtraTrees OOB {et.oob_score_:.4f}")
    else:
        print(f"  trees={n:3d}  (OOB 추정 불안정 — 일부 샘플이 모든 트리에 포함)")
for mf in (1, 4, 20):
    rf = RandomForestClassifier(n_estimators=300, max_features=mf, oob_score=True, random_state=0, n_jobs=4).fit(Xc, yc)
    print(f"  max_features={mf:2d}  RF OOB {rf.oob_score_:.4f}")

# [D] 외삽 한계와 단조 제약
print("\n[D] 외삽: y = 3x 학습 범위 [0,10], 예측 x=15")
Xl = rng.uniform(0, 10, (500, 1)); yl = 3 * Xl[:, 0] + rng.standard_normal(500)
hg = HistGradientBoostingRegressor(random_state=0).fit(Xl, yl)
print(f"  GBDT 예측 f(15) = {hg.predict([[15.0]])[0]:.2f}  (참값 45)")
print("\n[D2] 단조 증가 제약 (잡음 큰 y = x + 노이즈)")
Xm = rng.uniform(0, 1, (300, 1)); ym = Xm[:, 0] + 0.4 * rng.standard_normal(300)
grid = np.linspace(0, 1, 101).reshape(-1, 1)
for cst in (0, 1):
    h = HistGradientBoostingRegressor(monotonic_cst=[cst], max_iter=200, random_state=0).fit(Xm, ym)
    p = h.predict(grid); drops = int(np.sum(np.diff(p) < -1e-9))
    print(f"  monotonic_cst={cst}: 예측이 감소하는 구간 수 {drops}/100")
