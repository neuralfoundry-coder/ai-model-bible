"""6장 실습: 일반화 실험 3종.
(1) 이중 하강: 랜덤 ReLU 특징 + 최소 노름 최소제곱
(2) 과적합 vs 드롭아웃 vs 가중치 감쇠 (작은 데이터 MLP)
(3) 미니 그로킹: 모듈러 덧셈 (a+b) mod 31 — 4000 에폭(CPU 약 3~5분). --quick 으로 생략 가능"""
import sys, torch, torch.nn as nn, torch.nn.functional as F

# ---------- (1) 이중 하강 ----------
torch.manual_seed(0)
n_tr, d = 40, 5
def target(X): return torch.sin(X @ torch.ones(d) / d**0.5 * 2)
Xtr = torch.randn(n_tr, d); ytr = target(Xtr) + 0.1 * torch.randn(n_tr)
Xte = torch.randn(2000, d); yte = target(Xte)
print("[1] 이중 하강: 훈련 샘플 40개, 특징 수 p 를 늘리며 테스트 MSE (10회 평균)")
dd = []
for p in [5, 10, 20, 30, 36, 40, 44, 50, 80, 160, 400, 1600]:
    errs = []
    for seed in range(10):
        g = torch.Generator().manual_seed(seed)
        Wf = torch.randn(d, p, generator=g)
        phi = lambda X: F.relu(X @ Wf) / p**0.5
        beta = torch.linalg.pinv(phi(Xtr)) @ ytr        # 최소 노름 해
        errs.append(((phi(Xte) @ beta - yte)**2).mean().item())
    m = sum(errs) / len(errs); dd.append((p, m))
    print(f"  p={p:5d}  test MSE {m:9.3f}" + ("   ← 보간 임계점 p≈n" if p == 40 else ""))

# ---------- (2) 정규화 비교 ----------
torch.manual_seed(0)
D = 30
Wt = torch.randn(D)
def mk(n):
    X = torch.randn(n, D); y = ((X @ Wt + 0.8 * torch.randn(n)) > 0).long(); return X, y
Xa, ya = mk(100); Xb, yb = mk(5000)
def train(drop=0.0, wd=0.0, epochs=1500):
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Dropout(drop),
                      nn.Linear(256, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 2))
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=wd)
    for _ in range(epochs):
        loss = F.cross_entropy(m(Xa), ya); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        tr = (m(Xa).argmax(1) == ya).float().mean().item()
        te = (m(Xb).argmax(1) == yb).float().mean().item()
        te_loss = F.cross_entropy(m(Xb), yb).item()
    return tr, te, te_loss
print("\n[2] 훈련 100개 / 테스트 5000개, MLP 256-256, 1500 에폭")
for name, kw in [("정규화 없음", {}), ("드롭아웃 0.5", {"drop": 0.5}),
                 ("가중치 감쇠 0.1", {"wd": 0.1}), ("가중치 감쇠 1.0", {"wd": 1.0}),
                 ("드롭아웃+감쇠", {"drop": 0.5, "wd": 1.0})]:
    tr, te, tl = train(**kw)
    print(f"  {name:12s} train acc {tr:.3f}  test acc {te:.3f}  test loss {tl:.3f}")

# ---------- (3) 미니 그로킹 ----------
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
net = Net(); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1.0, betas=(0.9, 0.98))
print(f"\n[3] 그로킹: (a+b) mod {P}, 훈련 {ntr}쌍 / 테스트 {len(te_i)}쌍, 전배치 AdamW wd=1.0")
curve = []
for ep in range(1, 4001):
    loss = F.cross_entropy(net(pairs[tr_i]), labels[tr_i]); opt.zero_grad(); loss.backward(); opt.step()
    if ep % 50 == 0 or ep == 1:
        with torch.no_grad():
            tra = (net(pairs[tr_i]).argmax(1) == labels[tr_i]).float().mean().item()
            tea = (net(pairs[te_i]).argmax(1) == labels[te_i]).float().mean().item()
            wn = sum(p.norm()**2 for p in net.parameters()).sqrt().item()
        curve.append((ep, tra, tea))
        if ep in (1, 100, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000):
            print(f"  epoch {ep:5d}  train acc {tra:.3f}  test acc {tea:.3f}  |w| {wn:7.2f}")
if len(sys.argv) > 1 and sys.argv[-1].endswith(".json"):
    import json; json.dump({"dd": dd, "grok": curve}, open(sys.argv[-1], "w"))
