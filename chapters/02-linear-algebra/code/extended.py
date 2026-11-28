"""2장 확장 실습: 손계산 예제 검산, 최소제곱, 거듭제곱법, 저랭크 압축, einsum, 정밀도, 고차원 기하."""
import numpy as np
import torch
np.set_printoptions(precision=3, suppress=True)

# 1) 풀이 예제 1: 2층 MLP 순전파 검산
x = np.array([1.0, 2.0])
W1 = np.array([[1.0, -1.0], [2.0, 0.5], [-1.0, 1.0]]); b1 = np.array([0.0, -2.0, 0.5])
h = W1 @ x + b1; a = np.maximum(h, 0)
W2 = np.array([[1.0, 1.0, -2.0]]); b2 = np.array([0.5])
print("[예제1] h =", h, " ReLU(h) =", a, " y =", W2 @ a + b2)

# 2) 풀이 예제 2: 미니 어텐션 점수 QK^T / sqrt(d) 와 softmax
Q = np.array([[1.0, 0.0], [0.0, 2.0]]); K = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 1.0]])
S = Q @ K.T / np.sqrt(2)
P = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)
print("[예제2] 점수 S =\n", S, "\n softmax P =\n", P, "\n 행 합 =", P.sum(axis=1))

# 3) 고윳값 손계산 검산 + 거듭제곱법
A = np.array([[3.0, 1.0], [1.0, 2.0]])
print("[예제3] (5±√5)/2 =", (5 + np.sqrt(5)) / 2, (5 - np.sqrt(5)) / 2)
v = np.array([1.0, 0.0])
for it in range(1, 7):
    v = A @ v; v /= np.linalg.norm(v)
    print(f"  거듭제곱 {it}회: v = {v}, 레일리 몫 = {v @ A @ v:.4f}")

# 4) 사영과 최소제곱: 점 (0,1),(1,3),(2,4) 에 직선 y = w0 + w1 x 맞추기
X = np.array([[1, 0], [1, 1], [1, 2.0]]); y = np.array([1, 3, 4.0])
w = np.linalg.solve(X.T @ X, X.T @ y)
r = y - X @ w
print("[최소제곱] w =", w, " 잔차 =", r, " X^T r =", X.T @ r)

# 5) 저랭크 근사: 매끈한 '그림' 행렬을 SVD로 압축
rng = np.random.default_rng(0)
t = np.linspace(0, 1, 64)
img = np.outer(np.sin(3 * t), np.cos(2 * t)) + 0.5 * np.outer(t, t ** 2) + 0.05 * rng.normal(size=(64, 64))
U, s, Vt = np.linalg.svd(img)
for k in [1, 2, 5, 10]:
    approx = (U[:, :k] * s[:k]) @ Vt[:k]
    err = np.linalg.norm(img - approx) / np.linalg.norm(img)
    print(f"[SVD 압축] 랭크 {k:2d}: 숫자 {k*(64+64+1):5d}/4096개, 상대 오차 {err:.3f}")

# 6) einsum: 같은 계산을 세 가지로
B, T, D, H = 2, 4, 8, 3
Xt = torch.randn(B, T, D); Wt = torch.randn(D, H)
y1 = Xt @ Wt; y2 = torch.einsum("btd,dh->bth", Xt, Wt)
print("[einsum] 모양", tuple(y2.shape), " 최대 차이", float((y1 - y2).abs().max()))
q = torch.randn(B, T, D); k_ = torch.randn(B, T, D)
print("[einsum] 어텐션 점수 bqd,bkd->bqk 모양", tuple(torch.einsum("bqd,bkd->bqk", q, k_).shape))

# 7) 브로드캐스팅 함정: [N] - [N,1]
p = np.arange(3.0); q2 = np.arange(3.0).reshape(3, 1)
print("[함정] (p - q2).shape =", (p - q2).shape)

# 8) 정밀도: 내적을 fp32 / bf16 / fp16 으로
torch.manual_seed(0)
u = torch.randn(4096); w_ = torch.randn(4096)
ref = float((u.double() @ w_.double()))
for dt in [torch.float32, torch.bfloat16, torch.float16]:
    val = float(u.to(dt) @ w_.to(dt))
    print(f"[정밀도] {str(dt):15s} 내적 = {val:9.4f}  (float64 기준 {ref:.4f})")
print("[정밀도] fp16 최댓값", torch.finfo(torch.float16).max, " bf16 최댓값", f"{torch.finfo(torch.bfloat16).max:.3e}")
print("[정밀도] fp16(70000) =", float(torch.tensor(70000.0).to(torch.float16)),
      " bf16(70000) =", float(torch.tensor(70000.0).to(torch.bfloat16)))

# 9) 확인 문제 5: 무작위 단위벡터 내적의 분산 ~ 1/d
for d in [16, 256, 4096]:
    Z = rng.normal(size=(20000, d)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Y = rng.normal(size=(20000, d)); Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    dots = (Z * Y).sum(1)
    print(f"[고차원] d={d:5d}: 내적 분산 {dots.var():.6f}, 1/d = {1/d:.6f}")

# 10) 존슨-린덴스트라우스: 1000차원 점 50개를 무작위 사영
Xh = rng.normal(size=(50, 1000))
def pd(M):
    G = M @ M.T; n = np.diag(G); return np.sqrt(np.maximum(n[:, None] + n[None] - 2 * G, 0))[np.triu_indices(len(M), 1)]
for m in [10, 100, 500]:
    Pm = rng.normal(size=(1000, m)) / np.sqrt(m)
    ratio = pd(Xh @ Pm) / pd(Xh)
    print(f"[JL] 1000→{m:3d}차원: 거리 비율 최소 {ratio.min():.3f}, 최대 {ratio.max():.3f}")

# 11) RoPE 핵심: 회전 후 내적은 위치 '차이'에만 의존
def rot(th): return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
qv = np.array([1.0, 0.5]); kv = np.array([0.3, 1.0]); th = 0.4
for m_, n_ in [(2, 1), (7, 6), (10, 9), (5, 1)]:
    print(f"[RoPE] 위치 q={m_:2d}, k={n_}: 점수 = {(rot(m_*th) @ qv) @ (rot(n_*th) @ kv):.4f}")

# 12) 풀이 예제 4: 선형층 기울기 dL/dW = δ xᵀ, dL/dx = Wᵀ δ (autograd로 검산)
xg = torch.tensor([1.0, 2.0], requires_grad=True)
Wg = torch.tensor([[1.0, 1.0], [0.0, 1.0]], requires_grad=True)
tg = torch.tensor([2.0, 1.0])
L = 0.5 * ((Wg @ xg - tg) ** 2).sum(); L.backward()
print("[예제4] L =", float(L.detach()), " dL/dW =", Wg.grad.tolist(), " dL/dx =", xg.grad.tolist())

# 13) 풀이 예제 5: 공분산과 PCA
D2 = np.array([[-2.0, -1.0], [0.0, 0.0], [2.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
C = D2.T @ D2 / len(D2)
ev, evec = np.linalg.eigh(C)
print("[예제5] 공분산 C =\n", C, "\n 고윳값 =", ev, "\n 첫 주성분 =", evec[:, -1])

# 14) 풀이 예제 6: 인접 행렬과 메시지 전달
Ag = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0.0]]); xv = np.array([1, 0, 5.0])
Ah = Ag + np.eye(3); Dinv = np.diag(1 / Ah.sum(1))
print("[예제6] A x =", Ag @ xv, " 평균 집계 =", Dinv @ Ah @ xv, " A^2 =\n", Ag @ Ag)
