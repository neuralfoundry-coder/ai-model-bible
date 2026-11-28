"""10장 변형 실험: 손계산 검증, 군집 알고리즘 비교(moons/blobs), PCA 성분 수, 이상 탐지."""
import numpy as np
from sklearn.datasets import make_moons, make_blobs, load_digits
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

np.set_printoptions(precision=3, suppress=True)
print("[1] 손계산 k-means 검증")
X = np.array([[1, 1], [2, 1], [4, 3], [5, 4]], float)
c = np.array([[1, 1], [2, 1]], float)
for it in range(3):
    d = ((X[:, None] - c[None]) ** 2).sum(-1)
    a = d.argmin(1)
    J = d[np.arange(4), a].sum()
    print(f" iter{it}: assign={a.tolist()} J={J:.3f}")
    c = np.array([X[a == k].mean(0) for k in range(2)])
    print(f"   new centers={c.tolist()}")

print("[2] 손계산 PCA 검증")
P = np.array([[1, 2], [2, 3], [3, 4], [4, 4]], float)
Pc = P - P.mean(0)
C = Pc.T @ Pc / (len(P) - 1)
w, V = np.linalg.eigh(C)
print(" mean=", P.mean(0), " cov=\n", C)
print(" eigvals=", w[::-1], " explained=", w[::-1] / w.sum())
print(" pc1=", V[:, -1] * np.sign(V[0, -1]))

print("[3] 군집 알고리즘 비교 (ARI)")
data = {
    "moons": make_moons(500, noise=0.06, random_state=0),
    "blobs(불균등분산)": make_blobs(500, centers=3, cluster_std=[0.5, 1.5, 0.8], random_state=1),
}
for name, (Xd, y) in data.items():
    Xs = StandardScaler().fit_transform(Xd)
    k = len(set(y))
    algs = {
        "k-means": KMeans(k, n_init=10, random_state=0),
        "GMM": GaussianMixture(k, random_state=0),
        "ward": AgglomerativeClustering(k, linkage="ward"),
        "single": AgglomerativeClustering(k, linkage="single"),
        "DBSCAN": DBSCAN(eps=0.3, min_samples=5),
    }
    row = []
    for an, m in algs.items():
        lab = m.fit_predict(Xs)
        row.append(f"{an}={adjusted_rand_score(y, lab):.3f}")
    print(f" {name}: " + "  ".join(row))

print("[4] digits PCA 누적 설명 분산")
Xg, yg = load_digits(return_X_y=True)
p = PCA().fit(Xg)
cum = np.cumsum(p.explained_variance_ratio_)
for t in (0.5, 0.8, 0.9, 0.95, 0.99):
    print(f" {int(t*100)}% 도달 성분 수: {int(np.searchsorted(cum, t) + 1)}")
for n in (2, 10, 20):
    pn = PCA(n).fit(Xg)
    rec = pn.inverse_transform(pn.transform(Xg))
    print(f" n={n}: 복원 MSE={((Xg-rec)**2).mean():.3f}")

print("[5] 이상 탐지: 숫자 0만 학습, 다른 숫자 섞어 탐지")
normal = Xg[yg == 0]
odd = Xg[yg != 0][:20]
test = np.vstack([normal, odd]); truth = np.r_[np.zeros(len(normal)), np.ones(20)]
p10 = PCA(10).fit(normal)
err = ((test - p10.inverse_transform(p10.transform(test))) ** 2).mean(1)
iso = IsolationForest(random_state=0).fit(normal)
s_iso = -iso.score_samples(test)
from sklearn.metrics import roc_auc_score
print(f" 정상 {len(normal)}개 + 이상 20개")
print(f" PCA 복원오차 AUROC={roc_auc_score(truth, err):.3f}")
print(f" IsolationForest AUROC={roc_auc_score(truth, s_iso):.3f}")

print("[6] 더 어려운 설정: 0을 학습/평가로 분할, 이상은 숫자 6만")
rng = np.random.RandomState(0)
idx = rng.permutation(len(normal)); tr, te = normal[idx[:89]], normal[idx[89:]]
six = Xg[yg == 6][:20]
test2 = np.vstack([te, six]); truth2 = np.r_[np.zeros(len(te)), np.ones(20)]
p10b = PCA(10).fit(tr)
err2 = ((test2 - p10b.inverse_transform(p10b.transform(test2))) ** 2).mean(1)
s_iso2 = -IsolationForest(random_state=0).fit(tr).score_samples(test2)
print(f" 학습 정상 {len(tr)}개, 평가 정상 {len(te)}개 + 숫자6 20개")
print(f" PCA 복원오차 AUROC={roc_auc_score(truth2, err2):.3f}")
print(f" IsolationForest AUROC={roc_auc_score(truth2, s_iso2):.3f}")
