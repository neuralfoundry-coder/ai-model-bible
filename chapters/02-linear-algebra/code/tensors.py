"""2장 실습: NumPy/PyTorch 텐서로 벡터·행렬·내적·변환 체험."""
import numpy as np
import torch

# 1) 벡터 = 화살표. 길이와 방향
a = np.array([3.0, 4.0]); b = np.array([4.0, 3.0]); c = np.array([-4.0, 3.0])
print("|a| =", np.linalg.norm(a))
cos = lambda u, v: u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
print(f"cos(a,b) = {cos(a, b):.3f}   cos(a,c) = {cos(a, c):.3f}")

# 2) 내적 = 닮음: 단어 임베딩 흉내 (차원: [귀여움, 크기, 날개])
words = {"강아지": [0.9, 0.3, 0.0], "고양이": [0.95, 0.25, 0.0],
         "독수리": [0.2, 0.5, 1.0], "비행기": [0.0, 0.9, 0.9]}
E = {k: np.array(v) for k, v in words.items()}
for w in ["고양이", "독수리", "비행기"]:
    print(f"강아지·{w} 코사인 유사도 = {cos(E['강아지'], E[w]):.3f}")

# 3) 행렬 = 변환: 90도 회전, 가로 2배 늘이기
R = np.array([[0, -1], [1, 0]]); S = np.array([[2, 0], [0, 1]])
print("R @ [1,0] =", R @ np.array([1, 0]), "  S @ [1,1] =", S @ np.array([1, 1]))
print("S@R != R@S ?", not np.allclose(S @ R, R @ S))

# 4) 행렬 곱의 모양 규칙과 배치(batch) 처리: [B,T,D] @ [D,H] -> [B,T,H]
X = torch.randn(2, 5, 8); W = torch.randn(8, 3)
print("X", tuple(X.shape), "@ W", tuple(W.shape), "->", tuple((X @ W).shape))

# 5) 브로드캐스팅: [B,T,H] + [H]
bias = torch.ones(3)
print("브로드캐스팅 결과 모양:", tuple((X @ W + bias).shape))

# 6) 고윳값·SVD: 행렬이 가장 많이 늘이는 방향
A = np.array([[3.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eigh(A)
print("고윳값:", np.round(vals, 3))
U, s, Vt = np.linalg.svd(np.random.default_rng(0).normal(size=(100, 50)))
M = np.random.default_rng(1).normal(size=(100, 3)) @ np.random.default_rng(2).normal(size=(3, 50))
print("랭크-3 행렬의 특잇값 상위 5개:", np.round(np.linalg.svd(M, compute_uv=False)[:5], 3))

# 7) 속도: 파이썬 이중 루프 vs 행렬 곱
import time
n = 200; P = np.random.rand(n, n); Q = np.random.rand(n, n)
t = time.perf_counter()
out = [[sum(P[i, k] * Q[k, j] for k in range(n)) for j in range(n)] for i in range(n)]
t_loop = time.perf_counter() - t
t = time.perf_counter(); _ = P @ Q; t_mm = time.perf_counter() - t
print(f"{n}x{n} 곱: 루프 {t_loop:.2f}s, 행렬곱 {t_mm*1000:.3f}ms (약 {t_loop/t_mm:,.0f}배)")
