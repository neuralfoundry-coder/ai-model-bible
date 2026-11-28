"""5장 실습: 옵티마이저 레이스.
(1) 2차원 로젠브록 계곡에서 SGD·Momentum·Adam·Lion 궤적 비교
(2) 작은 MLP 분류에서 SGD·Momentum·AdamW·Lion·Muon·Schedule-Free AdamW 비교
모든 옵티마이저를 직접 구현한다(교육용). CPU 1~2분."""
import json, math, sys, torch

def rosen(p): return (1 - p[0])**2 + 100 * (p[1] - p[0]**2)**2

class SGD:
    def __init__(s, ps, lr, momentum=0.0, wd=0.0):
        s.ps, s.lr, s.mu, s.wd = list(ps), lr, momentum, wd
        s.buf = [torch.zeros_like(p) for p in s.ps]
    @torch.no_grad()
    def step(s):
        for p, b in zip(s.ps, s.buf):
            g = p.grad + s.wd * p
            b.mul_(s.mu).add_(g); p.sub_(s.lr * b)

class AdamW:
    def __init__(s, ps, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        s.ps, s.lr, s.b1, s.b2, s.eps, s.wd, s.t = list(ps), lr, b1, b2, eps, wd, 0
        s.m = [torch.zeros_like(p) for p in s.ps]; s.v = [torch.zeros_like(p) for p in s.ps]
    @torch.no_grad()
    def step(s):
        s.t += 1
        for p, m, v in zip(s.ps, s.m, s.v):
            m.mul_(s.b1).add_((1 - s.b1) * p.grad)
            v.mul_(s.b2).add_((1 - s.b2) * p.grad**2)
            mh = m / (1 - s.b1**s.t); vh = v / (1 - s.b2**s.t)
            p.mul_(1 - s.lr * s.wd)                  # 분리된 가중치 감쇠(AdamW)
            p.sub_(s.lr * mh / (vh.sqrt() + s.eps))

class Lion:
    def __init__(s, ps, lr, b1=0.9, b2=0.99, wd=0.0):
        s.ps, s.lr, s.b1, s.b2, s.wd = list(ps), lr, b1, b2, wd
        s.m = [torch.zeros_like(p) for p in s.ps]
    @torch.no_grad()
    def step(s):
        for p, m in zip(s.ps, s.m):
            u = torch.sign(s.b1 * m + (1 - s.b1) * p.grad)
            p.mul_(1 - s.lr * s.wd).sub_(s.lr * u)
            m.mul_(s.b2).add_((1 - s.b2) * p.grad)

def newton_schulz(G, steps=5):
    """Muon의 핵심: G를 직교 행렬(UV^T)에 가깝게 만든다. 계수는 Jordan(2024) 구현값."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X

class Muon:
    """2차원 가중치 행렬엔 Muon, 나머지(편향 등)는 내부 AdamW."""
    def __init__(s, ps, lr, momentum=0.95, adam_lr=3e-3):
        ps = list(ps)
        s.mats = [p for p in ps if p.ndim == 2]; s.lr, s.mu = lr, momentum
        s.buf = [torch.zeros_like(p) for p in s.mats]
        s.adam = AdamW([p for p in ps if p.ndim != 2], adam_lr)
    @torch.no_grad()
    def step(s):
        for p, b in zip(s.mats, s.buf):
            b.mul_(s.mu).add_(p.grad)
            g = p.grad + s.mu * b                      # 네스테로프
            o = newton_schulz(g)
            p.sub_(s.lr * max(1, p.shape[0] / p.shape[1])**0.5 * o)
        s.adam.step()

class ScheduleFreeAdamW:
    """Defazio et al.(2024) Schedule-Free AdamW의 간소화 버전(워밍업 포함)."""
    def __init__(s, ps, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, warmup=50):
        s.ps, s.lr, s.b1, s.b2, s.eps, s.wd, s.warm, s.t = list(ps), lr, b1, b2, eps, wd, warmup, 0
        s.z = [p.detach().clone() for p in s.ps]; s.x = [p.detach().clone() for p in s.ps]
        s.v = [torch.zeros_like(p) for p in s.ps]; s.wsum = 0.0
    @torch.no_grad()
    def step(s):              # p 에는 y(기울기를 계산하는 점)가 들어 있다
        s.t += 1
        lr = s.lr * min(1.0, s.t / s.warm)
        s.wsum += lr**2; c = lr**2 / s.wsum
        for p, z, x, v in zip(s.ps, s.z, s.x, s.v):
            v.mul_(s.b2).add_((1 - s.b2) * p.grad**2)
            vh = v / (1 - s.b2**s.t)
            z.sub_(lr * (p.grad / (vh.sqrt() + s.eps) + s.wd * p))
            x.mul_(1 - c).add_(c * z)                 # x: z의 가중 평균(평가용)
            p.copy_((1 - s.b1) * z + s.b1 * x)        # y: z와 x 사이의 보간
    @torch.no_grad()
    def eval_params(s):
        return [x.clone() for x in s.x]

# ---------- (1) 로젠브록 궤적 ----------
def trajectory(make, steps):
    p = torch.tensor([-1.5, 2.0], requires_grad=True); opt = make([p]); path = [p.tolist()]
    for _ in range(steps):
        loss = rosen(p); p.grad = None; loss.backward(); opt.step(); path.append(p.tolist())
    return path

configs = {
    "SGD":      lambda ps: SGD(ps, 1e-3),
    "Momentum": lambda ps: SGD(ps, 1e-3, momentum=0.9),
    "Adam":     lambda ps: AdamW(ps, 0.05),
    "Lion":     lambda ps: Lion(ps, 0.01),
}
paths = {}
print("[1] 로젠브록 (출발 (-1.5, 2.0), 최솟값 (1,1)), 500스텝")
for name, mk in configs.items():
    path = trajectory(mk, 500); paths[name] = path
    x, y = path[-1]
    print(f"  {name:9s} 끝점 ({x:6.3f}, {y:6.3f})  손실 {rosen(torch.tensor([x, y])).item():.4f}")
if len(sys.argv) > 1:
    json.dump({k: v[::5] for k, v in paths.items()}, open(sys.argv[1], "w"))

# ---------- (2) MLP 레이스 ----------
torch.manual_seed(0)
N, D, C = 4000, 10, 4
Xall = torch.randn(N, D); Wt = torch.randn(D, 16); Vt = torch.randn(16, C)
yall = (torch.tanh(Xall @ Wt) @ Vt).argmax(1)
Xtr, ytr, Xte, yte = Xall[:3000], yall[:3000], Xall[3000:], yall[3000:]

def make_mlp():
    torch.manual_seed(1)
    return torch.nn.Sequential(torch.nn.Linear(D, 128), torch.nn.ReLU(),
                               torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, C))

race = {
    "SGD":         lambda ps: SGD(ps, 0.05),
    "Momentum":    lambda ps: SGD(ps, 0.05, momentum=0.9),
    "AdamW":       lambda ps: AdamW(ps, 3e-3, wd=0.01),
    "Lion":        lambda ps: Lion(ps, 3e-4, wd=0.1),
    "Muon":        lambda ps: Muon(ps, 0.02),
    "SF-AdamW":    lambda ps: ScheduleFreeAdamW(ps, 3e-3, wd=0.01),
}
print("\n[2] MLP 분류 (배치 64, 600스텝)  — 스텝 50/200/600의 훈련 손실, 최종 테스트 정확도")
for name, mk in race.items():
    model = make_mlp(); opt = mk(model.parameters()); g = torch.Generator().manual_seed(2); log = []
    for step in range(1, 601):
        idx = torch.randint(0, 3000, (64,), generator=g)
        loss = torch.nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx])
        model.zero_grad(); loss.backward(); opt.step()
        if step in (50, 200, 600):
            with torch.no_grad():
                log.append(torch.nn.functional.cross_entropy(model(Xtr), ytr).item())
    with torch.no_grad():
        if isinstance(opt, ScheduleFreeAdamW):     # 평가는 x(평균점)로
            for p, x in zip(model.parameters(), opt.eval_params()): p.copy_(x)
        acc = (model(Xte).argmax(1) == yte).float().mean().item()
    print(f"  {name:9s} loss@50 {log[0]:.3f}  @200 {log[1]:.3f}  @600 {log[2]:.3f}  test acc {acc:.3f}")
