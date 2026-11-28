"""42장 보조 실습 2: GPU 없이 도는 압축 실험실 (순수 PyTorch, CPU 수 초).
 (A) 지식 증류: 합성 분류 문제에서 정답 라벨만 vs 교사의 소프트 타깃(T=1,4)으로 학생 학습
 (B) 가지치기: 이상치 입력 채널이 있는 선형층에서 크기 기준 vs Wanda(|W|·||X||) 50% / 2:4
 (C) 투기적 디코딩: 수락률 a, 초안 길이 k에 따른 기대 토큰 수와 이론 가속
실행: python compress_lab.py
"""
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

# ---------- (A) 지식 증류 ----------
D, C = 20, 10
def make(n):
    x = torch.randn(n, D)
    W = torch.Generator().manual_seed(1)
    proj = torch.randn(D, C, generator=W)
    logits = torch.tanh(x) @ proj + 0.5 * (x[:, :C] ** 2)
    return x, logits.argmax(1)
xtr, ytr = make(300)      # 학생에게는 데이터가 적다
xbig, ybig = make(20000)  # 교사는 많은 데이터로 학습
xte, yte = make(5000)
def mlp(h): return nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, C))
def acc(m): return (m(xte).argmax(1) == yte).float().mean().item()
def fit(m, x, y=None, teacher=None, T=1.0, alpha=0.0, steps=1500):
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(steps):
        z = m(x); loss = 0
        if y is not None: loss = (1 - alpha) * F.cross_entropy(z, y)
        if teacher is not None:
            with torch.no_grad(): zt = teacher(x)
            loss = loss + alpha * T * T * F.kl_div(F.log_softmax(z / T, 1), F.softmax(zt / T, 1), reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    return m
teacher = fit(mlp(256), xbig, ybig, steps=2000)
print("(A) 지식 증류 — 학생 MLP(은닉 16), 학습 예 300개")
print(f"  교사(은닉 256, 2만 개로 학습) 테스트 정확도 {acc(teacher):.3f}")
for name, kw in [("정답 라벨만", dict(alpha=0.0)),
                 ("증류 T=1 (α=0.9)", dict(teacher=teacher, T=1.0, alpha=0.9)),
                 ("증류 T=4 (α=0.9)", dict(teacher=teacher, T=4.0, alpha=0.9))]:
    torch.manual_seed(0)
    s = fit(mlp(16), xtr, ytr, **kw)
    print(f"  학생 {name:16s} 테스트 정확도 {acc(s):.3f}")

# ---------- (B) 가지치기 ----------
torch.manual_seed(0)
din, dout, n = 256, 256, 512
W = torch.randn(dout, din) * 0.02
X = torch.randn(n, din); X[:, ::32] *= 20         # 흩어진 입력 채널 8개가 이상치(활성값이 20배)
Y = X @ W.T
def err(Wp): return ((X @ Wp.T - Y).norm() / Y.norm()).item()
def prune_unstructured(score, frac=0.5):
    thr = score.flatten().kthvalue(int(score.numel() * frac)).values
    return W * (score > thr)
def prune_24(score):
    s = score.reshape(dout, -1, 4)
    idx = s.argsort(-1)[..., :2]                 # 4개 중 점수 낮은 2개 제거
    mask = torch.ones_like(s).scatter_(-1, idx, 0).reshape(dout, din)
    return W * mask
mag = W.abs(); wanda = W.abs() * X.norm(dim=0)
print("(B) 가지치기 — 256x256 선형층, 이상치 입력 채널 8개, 출력 상대 오차(낮을수록 좋음)")
print(f"  50% 비구조적: 크기 기준 {err(prune_unstructured(mag)):.3f} / Wanda {err(prune_unstructured(wanda)):.3f}")
print(f"  2:4 반구조적: 크기 기준 {err(prune_24(mag)):.3f} / Wanda {err(prune_24(wanda)):.3f}")

# ---------- (C) 투기적 디코딩 ----------
print("(C) 투기적 디코딩 — 검증 1회당 기대 생성 토큰 E=(1-a^(k+1))/(1-a), 초안 비용 비 c=0.05")
print("   a \\ k    " + "".join(f"k={k:<14d}" for k in (2, 4, 8)))
for a in (0.5, 0.7, 0.8, 0.9):
    row = []
    for k in (2, 4, 8):
        E = (1 - a ** (k + 1)) / (1 - a)
        speed = E / (k * 0.05 + 1)
        row.append(f"E={E:4.2f} x{speed:4.2f}  ")
    print(f"  {a:.1f}      " + "".join(row))
