"""8장 확장 실습: 손계산 검증, 미니 SMO, 커널 근사, SVR, One-class SVM, 확률 보정."""
import time
import numpy as np
from sklearn.datasets import make_moons, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC, SVR, OneClassSVM
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.metrics import brier_score_loss
from sklearn.calibration import CalibratedClassifierCV

# [A] 풀이 예제 1 검증: 점 3개 하드 마진
X = np.array([[1.0, 1.0], [2.0, 3.0], [3.0, 3.0]]); y = np.array([-1, 1, 1])
m = SVC(kernel="linear", C=1e6).fit(X, y)
print("[A] 점 3개 하드 마진")
print(f"  w = {np.round(m.coef_[0], 4)}  b = {m.intercept_[0]:.4f}  마진 폭 = {2/np.linalg.norm(m.coef_[0]):.4f}")
print(f"  서포트 벡터 = {m.support_vectors_.tolist()}  |alpha| = {np.round(np.abs(m.dual_coef_[0]), 4)}")

# [B] 미니 SMO (단순화 버전, 선형 커널) vs scikit-learn
def simple_smo(X, y, C=1.0, tol=1e-4, max_passes=20, seed=0):
    rng = np.random.default_rng(seed); n = len(y); a = np.zeros(n); b = 0.0
    K = X @ X.T; passes = 0; it = 0
    while passes < max_passes:
        changed = 0
        for i in range(n):
            Ei = (a * y) @ K[:, i] + b - y[i]
            if (y[i]*Ei < -tol and a[i] < C) or (y[i]*Ei > tol and a[i] > 0):
                j = rng.integers(n - 1); j += j >= i
                Ej = (a * y) @ K[:, j] + b - y[j]
                ai, aj = a[i], a[j]
                if y[i] != y[j]: L, H = max(0, aj-ai), min(C, C+aj-ai)
                else: L, H = max(0, ai+aj-C), min(C, ai+aj)
                eta = 2*K[i, j] - K[i, i] - K[j, j]
                if L == H or eta >= 0: continue
                a[j] = np.clip(aj - y[j]*(Ei-Ej)/eta, L, H)
                if abs(a[j]-aj) < 1e-7: continue
                a[i] = ai + y[i]*y[j]*(aj-a[j])
                b1 = b - Ei - y[i]*(a[i]-ai)*K[i, i] - y[j]*(a[j]-aj)*K[i, j]
                b2 = b - Ej - y[i]*(a[i]-ai)*K[i, j] - y[j]*(a[j]-aj)*K[j, j]
                b = b1 if 0 < a[i] < C else b2 if 0 < a[j] < C else (b1+b2)/2
                changed += 1
        it += 1
        passes = passes + 1 if changed == 0 else 0
    return (a*y) @ X, b, a, it

Xb, yb = make_classification(n_samples=200, n_features=2, n_redundant=0, n_clusters_per_class=1, class_sep=1.5, random_state=3)
yb = 2*yb - 1
t = time.time(); w, b, a, it = simple_smo(Xb, yb, C=1.0); ts = time.time()-t
sk = SVC(kernel="linear", C=1.0).fit(Xb, yb)
print("\n[B] 미니 SMO vs scikit-learn (n=200, C=1)")
print(f"  미니 SMO : w={np.round(w,3)} b={b:.3f}  SV {(a>1e-6).sum()}개  정확도 {np.mean(np.sign(Xb@w+b)==yb):.3f}  ({it}회 순회, {ts:.2f}s)")
print(f"  sklearn  : w={np.round(sk.coef_[0],3)} b={sk.intercept_[0]:.3f}  SV {sk.n_support_.sum()}개  정확도 {sk.score(Xb,yb):.3f}")

# [C] 커널 근사: 정확 RBF-SVM vs 랜덤 푸리에 특성 / 니스트룀 + 선형 SVM
Xm, ym = make_moons(n_samples=20000, noise=0.25, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.25, random_state=0)
print("\n[C] moons 2만 개: 정확 커널 vs 근사 (gamma=1)")
t = time.time(); ex = SVC(kernel="rbf", gamma=1, C=1).fit(Xtr, ytr); te = time.time()-t
t = time.time(); acc = ex.score(Xte, yte); tp = time.time()-t
print(f"  정확 RBF-SVC         test {acc:.4f}  학습 {te:5.2f}s  예측 {tp:5.2f}s  SV {ex.n_support_.sum()}")
for name, feat in [("RFF D=100", RBFSampler(gamma=1, n_components=100, random_state=0)),
                   ("RFF D=1000", RBFSampler(gamma=1, n_components=1000, random_state=0)),
                   ("Nystroem m=100", Nystroem(gamma=1, n_components=100, random_state=0))]:
    p = make_pipeline(feat, LinearSVC(C=1, max_iter=20000))
    t = time.time(); p.fit(Xtr, ytr); te = time.time()-t
    t = time.time(); acc = p.score(Xte, yte); tp = time.time()-t
    print(f"  {name:20s} test {acc:.4f}  학습 {te:5.2f}s  예측 {tp:5.2f}s")

# [D] SVR: epsilon 튜브 폭과 서포트 벡터 수
rng = np.random.default_rng(0)
xs = np.sort(rng.uniform(0, 6, 200))[:, None]; ys = np.sin(xs[:, 0]) + rng.normal(0, 0.1, 200)
print("\n[D] SVR(RBF, C=10) sin 회귀: epsilon 에 따른 SV 수와 RMSE")
for eps in [0.01, 0.1, 0.2, 0.5]:
    r = SVR(kernel="rbf", C=10, epsilon=eps).fit(xs, ys)
    rmse = np.sqrt(np.mean((r.predict(xs) - np.sin(xs[:, 0]))**2))
    print(f"  epsilon={eps:<5} SV {len(r.support_):3d}/200  참함수 대비 RMSE {rmse:.4f}")

# [E] One-class SVM 이상 탐지
normal = rng.normal(0, 1, (500, 2)); test_n = rng.normal(0, 1, (200, 2)); outl = rng.uniform(-6, 6, (200, 2))
outl = outl[np.linalg.norm(outl, axis=1) > 4][:100]
print("\n[E] One-class SVM (정상 500개로 학습, 반경 4 밖 이상치 100개)")
for nu in [0.01, 0.05, 0.2]:
    oc = OneClassSVM(kernel="rbf", gamma=0.5, nu=nu).fit(normal)
    print(f"  nu={nu:<5} 학습 이상 비율 {np.mean(oc.predict(normal)==-1):.3f}  정상 테스트 오탐 {np.mean(oc.predict(test_n)==-1):.3f}  이상치 탐지율 {np.mean(oc.predict(outl)==-1):.3f}")

# [F] 확률 출력: 플랫 스케일링 전후
Xp, yp = make_moons(n_samples=2000, noise=0.3, random_state=2)
Xtr, Xte, ytr, yte = train_test_split(Xp, yp, test_size=0.5, random_state=2)
raw = SVC(kernel="rbf", gamma=1, C=1).fit(Xtr, ytr)
dec = raw.decision_function(Xte)
s = CalibratedClassifierCV(SVC(kernel="rbf", gamma=1, C=1), method="sigmoid", cv=5, ensemble=False).fit(Xtr, ytr); naive = 1/(1+np.exp(-dec))
print("\n[F] 확률 보정 (moons 2000개)")
print(f"  결정값에 그냥 시그모이드  Brier {brier_score_loss(yte, naive):.4f}")
print(f"  플랫 스케일링(5겹 CV 보정)     Brier {brier_score_loss(yte, s.predict_proba(Xte)[:,1]):.4f}")
