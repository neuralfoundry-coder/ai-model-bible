"""10장 실습: 손글씨 숫자(8x8, 1,797장)로 k-means·GMM·PCA·t-SNE·UMAP 비교.
레이블은 학습에 쓰지 않고 '채점'에만 쓴다. 결과 지도는 SVG 로 저장한다."""
import os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

d = load_digits(); X, y = d.data, d.target
Xs = StandardScaler().fit_transform(X)
print(f"데이터 {X.shape}, 클래스 {len(set(y))}개")

# 1. PCA: 분산 설명 비율
pca = PCA().fit(Xs)
cum = np.cumsum(pca.explained_variance_ratio_)
print("\n[1] PCA 누적 설명 분산:", {k: round(float(cum[k-1]), 3) for k in [2, 10, 20, 30, 40]})
print("    90% 를 설명하는 주성분 수:", int(np.searchsorted(cum, 0.90) + 1), "/ 64")

# 2. k-means: k 고르기 (관성 · 실루엣)
print("\n[2] k-means k 선택")
for k in [5, 8, 10, 12, 15]:
    km = KMeans(k, n_init=10, random_state=0).fit(Xs)
    print(f"  k={k:2d}  관성(inertia) {km.inertia_:9.0f}  실루엣 {silhouette_score(Xs, km.labels_):.3f}  ARI {ARI(y, km.labels_):.3f}")

# 3. 표현 공간에 따라 군집 품질이 어떻게 바뀌는가
print("\n[3] 같은 k=10 군집, 다른 표현 공간 (ARI: 실제 숫자와의 일치도, 1=완벽, 0=무작위)")
t = time.time(); Z_tsne = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xs); t_tsne = time.time() - t
reps = {"원본 64차원": Xs, "PCA 10차원": PCA(10, random_state=0).fit_transform(Xs),
        "PCA 2차원": PCA(2, random_state=0).fit_transform(Xs), "t-SNE 2차원": Z_tsne}
try:
    import umap
    t = time.time(); Z_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Xs); t_umap = time.time() - t
    reps["UMAP 2차원"] = Z_umap
except Exception as e:
    print("  (UMAP 생략:", e, ")"); Z_umap = None
for name, Z in reps.items():
    km = KMeans(10, n_init=10, random_state=0).fit(Z)
    gm = GaussianMixture(10, covariance_type="full", n_init=3, random_state=0).fit(Z)
    knn = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
    print(f"  {name:12s}  k-means ARI {ARI(y, km.labels_):.3f}  GMM ARI {ARI(y, gm.predict(Z)):.3f}  (참고: 5-NN 정확도 {knn:.3f})")
print(f"  t-SNE {t_tsne:.1f}s" + (f", UMAP {t_umap:.1f}s" if Z_umap is not None else ""))

# 4. 다른 군집 알고리즘 (t-SNE 지도 위)
print("\n[4] t-SNE 지도 위 다른 군집 알고리즘")
ag = AgglomerativeClustering(10, linkage="ward").fit(Z_tsne)
db = DBSCAN(eps=2.5, min_samples=10).fit(Z_tsne)
nclu = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
print(f"  계층적(Ward)  ARI {ARI(y, ag.labels_):.3f}")
print(f"  DBSCAN(eps=2.5)  군집 {nclu}개, 잡음점 {(db.labels_ == -1).sum()}개, ARI {ARI(y, db.labels_):.3f}")

# 5. GMM: BIC 로 성분 수 고르기 (PCA 10차원)
Zp = reps["PCA 10차원"]
print("\n[5] GMM 성분 수별 BIC (PCA 10차원, 낮을수록 좋음)")
for k in [4, 8, 10, 12, 16, 20]:
    g = GaussianMixture(k, covariance_type="full", random_state=0).fit(Zp)
    print(f"  K={k:2d}  BIC {g.bic(Zp):9.0f}")

# 6. 지도 그리기 → SVG
def scatter_svg(Z, labels, title, path):
    W, H, pad = 360, 330, 20
    zx = (Z[:, 0] - Z[:, 0].min()) / np.ptp(Z[:, 0]); zy = (Z[:, 1] - Z[:, 1].min()) / np.ptp(Z[:, 1])
    pal = ["#2563EB", "#F59E0B", "#10B981", "#DC2626", "#7C3AED", "#0EA5E9", "#DB2777", "#65A30D", "#64748B", "#EA580C"]
    out = [f'<g><text x="{W/2}" y="18" text-anchor="middle" font-size="15" font-weight="700">{title}</text>']
    for (a, b), l in zip(np.c_[zx, zy], labels):
        out.append(f'<circle cx="{pad + a*(W-2*pad):.1f}" cy="{30 + (1-b)*(H-50):.1f}" r="1.8" fill="{pal[l]}" fill-opacity="0.75"/>')
    for l in range(10):
        m = labels == l
        cx, cy = pad + np.median(zx[m])*(W-2*pad), 30 + (1-np.median(zy[m]))*(H-50)
        out.append(f'<text x="{cx:.0f}" y="{cy+5:.0f}" text-anchor="middle" font-size="16" font-weight="700" fill="#0F172A" stroke="#FFFFFF" stroke-width="3" paint-order="stroke">{l}</text>')
    return "\n".join(out) + "</g>"

if len(sys.argv) > 1:
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 380" font-family="Pretendard, sans-serif">',
           '<rect width="760" height="380" fill="#F8FAFC"/>',
           '<g transform="translate(10,10)">' + scatter_svg(reps["PCA 2차원"], y, "PCA 2차원 (선형)", None) + '</g>',
           '<g transform="translate(390,10)">' + scatter_svg(Z_tsne, y, "t-SNE 2차원 (비선형)", None) + '</g>',
           '<text x="380" y="370" text-anchor="middle" font-size="13" fill="#475569">색과 숫자는 실제 레이블(학습에는 사용하지 않음). 1,797장의 8×8 손글씨 숫자.</text>',
           '</svg>']
    open(sys.argv[1], "w").write("\n".join(svg)); print("\nSVG 저장:", sys.argv[1])
