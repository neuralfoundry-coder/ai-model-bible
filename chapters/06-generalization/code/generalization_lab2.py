"""6장 확장 실습: 일반화 실험 4종 (CPU 수 분).
(A) 편향²·분산 분해: 다항식 차수별, 데이터셋 500개를 새로 뽑아 측정
(B) L1 vs L2: 같은 회귀 문제에서 0이 된 계수 수
(C) 조기 종료: 검증 손실 바닥 에폭과 그때의 테스트 손실
(D) 라벨 스무딩과 보정(ECE)
(E) 그로킹 대조군: weight_decay=0 (확인 문제 5)  --quick 으로 생략"""
import sys, warnings, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import Lasso, Ridge
warnings.filterwarnings("ignore")

# ---------- (A) 편향-분산 분해 ----------
rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
sigma = 0.3
xs = np.linspace(0.05, 0.95, 50)           # 평가 지점
print("[A] 편향²-분산 분해: 훈련 점 12개, 데이터셋 500개, 잡음 σ=0.3 (σ²=0.09)")
for deg in [0, 1, 3, 4, 5, 7]:
    preds = []
    for _ in range(500):
        x = rng.uniform(0, 1, 12); y = f(x) + sigma * rng.normal(size=12)
        c = np.polyfit(x, y, deg)
        preds.append(np.polyval(c, xs))
    P = np.array(preds)
    bias2 = ((P.mean(0) - f(xs))**2).mean()
    var = P.var(0).mean()
    print(f"  차수 {deg:2d}  편향² {bias2:10.4f}  분산 {var:12.4f}  합+σ² {bias2+var+sigma**2:12.4f}")

# ---------- (B) L1 vs L2 ----------
rng = np.random.default_rng(1)
n, d = 80, 50
w_true = np.zeros(d); w_true[:5] = [3, -2, 1.5, 1, -1]
X = rng.normal(size=(n, d)); y = X @ w_true + 0.5 * rng.normal(size=n)
Xt = rng.normal(size=(2000, d)); yt = Xt @ w_true
print("\n[B] 진짜 계수 50개 중 5개만 0이 아님, 훈련 80개")
for name, m in [("L2 α=1.0 ", Ridge(alpha=1.0)), ("L1 α=0.1 ", Lasso(alpha=0.1)),
                ("L1 α=0.5 ", Lasso(alpha=0.5))]:
    m.fit(X, y); w = m.coef_
    print(f"  {name} 정확히 0인 계수 {int((np.abs(w) < 1e-10).sum()):2d}/50  "
          f"test MSE {((Xt @ w + m.intercept_ - yt)**2).mean():.3f}  w[0] {w[0]:.3f}")

# ---------- (C) 조기 종료 ----------
torch.manual_seed(0)
D = 30; Wt = torch.randn(D)
def mk(n):
    X = torch.randn(n, D); return X, ((X @ Wt + 0.8 * torch.randn(n)) > 0).long()
Xa, ya = mk(100); Xv, yv = mk(500); Xb, yb = mk(5000)
def mlp():
    torch.manual_seed(1)
    return nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))
m = mlp(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.0)
best = (1e9, 0, 0.0, 0.0)
print("\n[C] 조기 종료: 훈련 100 / 검증 500 / 테스트 5000, 정규화 없음")
for ep in range(1, 1501):
    loss = F.cross_entropy(m(Xa), ya); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        vl = F.cross_entropy(m(Xv), yv).item()
        if vl < best[0]:
            best = (vl, ep, F.cross_entropy(m(Xb), yb).item(), (m(Xb).argmax(1) == yb).float().mean().item())
        if ep in (1, 10, 25, 50, 100, 200, 500, 1500):
            print(f"  epoch {ep:4d}  train loss {loss.item():.4f}  val loss {vl:.4f}")
print(f"  → 검증 손실 최소 epoch {best[1]} (val {best[0]:.3f}), 그때 test loss {best[2]:.3f}, test acc {best[3]:.3f}")
with torch.no_grad():
    print(f"  → 1500 에폭까지 갔을 때 test loss {F.cross_entropy(m(Xb), yb).item():.3f}, "
          f"test acc {(m(Xb).argmax(1) == yb).float().mean().item():.3f}")

# ---------- (D) 라벨 스무딩과 ECE ----------
def ece(logits, y, bins=10):
    p = logits.softmax(1); conf, pred = p.max(1); acc = (pred == y).float(); e = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (conf > lo) & (conf <= hi)
        if mask.any(): e += mask.float().mean() * (conf[mask].mean() - acc[mask].mean()).abs()
    return float(e), conf.mean().item()
print("\n[D] 라벨 스무딩: 같은 MLP 1500 에폭, 10구간 ECE")
for ls in [0.0, 0.1, 0.2]:
    m = mlp(); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.0)
    for _ in range(1500):
        loss = F.cross_entropy(m(Xa), ya, label_smoothing=ls); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        lg = m(Xb); e, c = ece(lg, yb)
        print(f"  smoothing {ls:.1f}  test acc {(lg.argmax(1)==yb).float().mean().item():.3f}  "
              f"평균 확신도 {c:.3f}  ECE {e:.3f}  test NLL {F.cross_entropy(lg, yb).item():.3f}")

# ---------- (E) 그로킹 대조군 ----------
if "--quick" in sys.argv: sys.exit()
P = 31
pairs = torch.tensor([(a, b) for a in range(P) for b in range(P)])
labels = (pairs[:, 0] + pairs[:, 1]) % P
perm = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(0))
ntr = int(0.5 * len(pairs)); tr_i, te_i = perm[:ntr], perm[ntr:]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(P, 128)
        s.mlp = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, P))
    def forward(s, ab): return s.mlp(s.emb(ab).flatten(1))
torch.manual_seed(0)
net = Net(); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.0, betas=(0.9, 0.98))
print(f"\n[E] 그로킹 대조군: 같은 설정, weight_decay=0")
for ep in range(1, 4001):
    loss = F.cross_entropy(net(pairs[tr_i]), labels[tr_i]); opt.zero_grad(); loss.backward(); opt.step()
    if ep in (1, 100, 500, 1000, 2000, 3000, 4000):
        with torch.no_grad():
            tra = (net(pairs[tr_i]).argmax(1) == labels[tr_i]).float().mean().item()
            tea = (net(pairs[te_i]).argmax(1) == labels[te_i]).float().mean().item()
            wn = sum(p.norm()**2 for p in net.parameters()).sqrt().item()
        print(f"  epoch {ep:5d}  train acc {tra:.3f}  test acc {tea:.3f}  |w| {wn:7.2f}")
