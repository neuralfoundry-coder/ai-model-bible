"""8장 실습: scikit-learn SVM — 마진, C, 커널, gamma 를 소형 데이터로 체험한다."""
import time
import numpy as np
from sklearn.datasets import make_blobs, make_circles, make_moons, load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression

# 1. 선형 SVM: 마진과 서포트 벡터
X, y = make_blobs(n_samples=60, centers=2, cluster_std=1.2, random_state=6)
print("[1] 선형 분리 가능한 점 60개, C에 따른 마진 변화")
for C in [0.01, 1, 100]:
    clf = SVC(kernel="linear", C=C).fit(X, y)
    w = clf.coef_[0]
    print(f"  C={C:<6} 마진 폭 2/||w|| = {2/np.linalg.norm(w):.3f}  서포트 벡터 {clf.n_support_.sum():2d}개  학습 정확도 {clf.score(X, y):.3f}")

# 2. 커널 비교: 동심원, 반달
print("\n[2] 비선형 데이터에서 커널 비교 (테스트 정확도)")
datasets = {
    "circles": make_circles(n_samples=400, noise=0.1, factor=0.4, random_state=0),
    "moons":   make_moons(n_samples=400, noise=0.2, random_state=0),
}
kernels = {
    "linear":   SVC(kernel="linear", C=1),
    "poly(d=2)": SVC(kernel="poly", degree=2, coef0=1, C=1),
    "poly(d=3)": SVC(kernel="poly", degree=3, coef0=1, C=1),
    "rbf":      SVC(kernel="rbf", gamma="scale", C=1),
}
print(f"  {'':10s}" + "".join(f"{k:>11s}" for k in kernels))
for name, (Xd, yd) in datasets.items():
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, random_state=0)
    row = []
    for k, m in kernels.items():
        row.append(make_pipeline(StandardScaler(), m).fit(Xtr, ytr).score(Xte, yte))
    print(f"  {name:10s}" + "".join(f"{a:11.3f}" for a in row))

# 3. 명시적 특성 사상: 동심원에 r^2 특성을 붙이면 선형 분리
Xc, yc = datasets["circles"]
Xc3 = np.c_[Xc, (Xc ** 2).sum(1)]
acc2 = LinearSVC(C=1, max_iter=10000).fit(Xc, yc).score(Xc, yc)
acc3 = LinearSVC(C=1, max_iter=10000).fit(Xc3, yc).score(Xc3, yc)
print(f"\n[3] 동심원 학습 정확도: 2D 선형 {acc2:.3f} → (x1, x2, x1²+x2²) 3D 선형 {acc3:.3f}")

# 4. RBF 의 C·gamma 격자: 과소적합 ↔ 과적합
Xm, ym = make_moons(n_samples=400, noise=0.3, random_state=1)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.5, random_state=1)
print("\n[4] moons(noise=0.3) RBF: 학습/테스트 정확도, 서포트 벡터 수")
for gamma in [0.1, 1, 10, 100]:
    for C in [0.1, 10]:
        m = SVC(kernel="rbf", gamma=gamma, C=C).fit(Xtr, ytr)
        print(f"  gamma={gamma:<5} C={C:<4}  train {m.score(Xtr, ytr):.3f}  test {m.score(Xte, yte):.3f}  SV {m.n_support_.sum():3d}")

# 5. 손글씨 숫자(8x8, 1797장): 교차검증으로 하이퍼파라미터 탐색
d = load_digits()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.25, random_state=0, stratify=d.target)
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = GridSearchCV(pipe, {"svc__C": [1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1]}, cv=5, n_jobs=-1)
t = time.time(); grid.fit(Xtr, ytr)
print(f"\n[5] digits RBF-SVM 최적 {grid.best_params_}  CV {grid.best_score_:.4f}  테스트 {grid.score(Xte, yte):.4f}  ({time.time()-t:.1f}s)")
lin = make_pipeline(StandardScaler(), LinearSVC(C=0.1, max_iter=20000)).fit(Xtr, ytr)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
print(f"    비교: LinearSVC 테스트 {lin.score(Xte, yte):.4f} | 로지스틱 회귀 테스트 {lr.score(Xte, yte):.4f}")
best = grid.best_estimator_[-1]
print(f"    서포트 벡터 {best.n_support_.sum()}개 / 학습 샘플 {len(ytr)}개")
