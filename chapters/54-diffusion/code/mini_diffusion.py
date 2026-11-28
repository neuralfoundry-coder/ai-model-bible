"""54장 실습: MNIST 미니 DDPM vs Flow Matching (MPS 수 분)
같은 작은 U-Net, 같은 학습 스텝으로 두 목적함수를 학습하고 샘플 품질(분류기 기반 지표)과 스텝 수 효과를 비교한다.
사용법: python mini_diffusion.py   (산출물: $BUILDSPACE/tmp/ch54, 샘플 그리드는 figures/ 로 저장)
"""
import os, math, time, torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import save_image

torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
OUT = os.path.join(os.environ.get("BUILDSPACE", "/Volumes/BuildSpace"), "tmp", "ch54"); os.makedirs(OUT, exist_ok=True)
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
STEPS = int(os.environ.get("STEPS", 3000)); BS = 128

ds = datasets.MNIST(OUT, train=True, download=True, transform=transforms.ToTensor())
X = (ds.data.float() / 255.0 * 2 - 1).unsqueeze(1)          # [60000,1,28,28], [-1,1]
Y = ds.targets
def batch():
    i = torch.randint(0, len(X), (BS,)); return X[i].to(dev)

# ---------- 작은 U-Net (시간 임베딩 포함) ----------
def t_embed(t, dim=64):                                         # t ∈ [0,1]
    f = torch.exp(torch.linspace(0, math.log(1000), dim // 2, device=t.device))
    a = t[:, None] * f[None] ; return torch.cat([a.sin(), a.cos()], -1)
class Block(nn.Module):
    def __init__(s, i, o, td=64):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, padding=1); s.c2 = nn.Conv2d(o, o, 3, padding=1)
        s.t = nn.Linear(td, o); s.n1 = nn.GroupNorm(8, o); s.n2 = nn.GroupNorm(8, o)
        s.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
    def forward(s, x, te):
        h = F.silu(s.n1(s.c1(x))) + s.t(te)[:, :, None, None]
        return F.silu(s.n2(s.c2(h))) + s.skip(x)
class UNet(nn.Module):
    def __init__(s, c=64):
        super().__init__()
        s.tm = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        s.inp = nn.Conv2d(1, c, 3, padding=1)
        s.d1 = Block(c, c); s.d2 = Block(c, 2 * c); s.mid = Block(2 * c, 2 * c)
        s.u2 = Block(4 * c, c); s.u1 = Block(2 * c, c); s.out = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, x, t):
        te = s.tm(t_embed(t)); h0 = s.inp(x)
        h1 = s.d1(h0, te)                       # 28
        h2 = s.d2(F.avg_pool2d(h1, 2), te)      # 14
        m = s.mid(F.avg_pool2d(h2, 2), te)      # 7
        u = s.u2(torch.cat([F.interpolate(m, scale_factor=2), h2], 1), te)
        u = s.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), te)
        return s.out(u)

# ---------- DDPM (선형 β, ε-예측) ----------
T = 1000
beta = torch.linspace(1e-4, 0.02, T, device=dev); alpha = 1 - beta; abar = torch.cumprod(alpha, 0)
def ddpm_loss(net, x0):
    t = torch.randint(0, T, (x0.size(0),), device=dev); eps = torch.randn_like(x0)
    xt = abar[t].sqrt()[:, None, None, None] * x0 + (1 - abar[t]).sqrt()[:, None, None, None] * eps
    return F.mse_loss(net(xt, t.float() / T), eps)
@torch.no_grad()
def ddpm_sample(net, n, steps=T):
    """steps<T 이면 DDIM(η=0) 결정적 샘플러로 건너뛴다."""
    x = torch.randn(n, 1, 28, 28, device=dev)
    if steps == T:
        for t in reversed(range(T)):
            tt = torch.full((n,), t, device=dev)
            eps = net(x, tt.float() / T)
            mean = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
            x = mean + (beta[t].sqrt() * torch.randn_like(x) if t > 0 else 0)
        return x.clamp(-1, 1)
    ts = torch.linspace(T - 1, 0, steps, device=dev).long()
    for i, t in enumerate(ts):
        eps = net(x, torch.full((n,), t.item(), device=dev).float() / T)
        x0 = (x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()
        ab_prev = abar[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=dev)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x.clamp(-1, 1)

# ---------- Flow Matching (직선 경로, 속도 예측) ----------
def fm_loss(net, x1):
    x0 = torch.randn_like(x1); t = torch.rand(x1.size(0), device=dev)
    xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
    return F.mse_loss(net(xt, t), x1 - x0)
@torch.no_grad()
def fm_sample(net, n, steps=50):
    x = torch.randn(n, 1, 28, 28, device=dev); dt = 1.0 / steps
    for i in range(steps):                                       # 오일러 ODE 적분
        x = x + dt * net(x, torch.full((n,), i * dt, device=dev))
    return x.clamp(-1, 1)

# ---------- 평가용 작은 분류기 ----------
def train_classifier():
    clf = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Linear(128, 10)).to(dev)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    for s in range(1500):
        i = torch.randint(0, len(X), (256,))
        loss = F.cross_entropy(clf(X[i].to(dev)), Y[i].to(dev)); opt.zero_grad(); loss.backward(); opt.step()
    te = datasets.MNIST(OUT, train=False, download=True)
    xt = (te.data.float() / 255 * 2 - 1).unsqueeze(1)[:2000].to(dev)
    with torch.no_grad(): a = (clf(xt).argmax(-1).cpu() == te.targets[:2000]).float().mean()
    print(f"[평가 분류기] 테스트 정확도 {a*100:.2f}%"); return clf.eval()
@torch.no_grad()
def judge(clf, x):
    """신뢰도: 최대 softmax 확률 평균, 다양성: 예측 클래스 분포의 엔트로피(최대 ln10=2.303)"""
    p = clf(x).softmax(-1); conf = p.max(-1).values.mean().item()
    hist = torch.bincount(p.argmax(-1).cpu(), minlength=10).float(); q = hist / hist.sum()
    ent = -(q[q > 0] * q[q > 0].log()).sum().item()
    return conf, ent

def train(kind):
    torch.manual_seed(1)
    net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-4)
    lossf = ddpm_loss if kind == "ddpm" else fm_loss; t0 = time.time()
    for s in range(1, STEPS + 1):
        loss = lossf(net, batch()); opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if s % 500 == 0 or s == 1: print(f"  [{kind}] step {s:5d} loss {loss.item():.4f}  ({time.time()-t0:.0f}s)")
    return net.eval()

if __name__ == "__main__":
    print("device:", dev, "| steps:", STEPS)
    clf = train_classifier()
    real = X[torch.randint(0, len(X), (500,))].to(dev)
    print("[기준] 실제 MNIST 500장: 신뢰도 %.3f, 엔트로피 %.3f" % judge(clf, real))
    print("[기준] 순수 가우시안 노이즈: 신뢰도 %.3f, 엔트로피 %.3f" % judge(clf, torch.randn(500, 1, 28, 28, device=dev).clamp(-1, 1)))
    nets = {}
    for kind in ["ddpm", "fm"]:
        nets[kind] = train(kind)
        print(f"  {kind} 파라미터 수 {sum(p.numel() for p in nets[kind].parameters())/1e6:.2f}M")
    print("\n[샘플 품질: 500장, 분류기 신뢰도 / 클래스 엔트로피 / 샘플링 시간]")
    for kind, steps_list in [("ddpm", [1000, 50, 10]), ("fm", [50, 10, 4])]:
        for st in steps_list:
            t0 = time.time(); torch.manual_seed(7)
            xs = torch.cat([(ddpm_sample if kind == "ddpm" else fm_sample)(nets[kind], 250, st) for _ in range(2)])
            if dev == "mps": torch.mps.synchronize()
            c, e = judge(clf, xs); name = {"ddpm": "DDPM" if st == 1000 else "DDIM", "fm": "FM-Euler"}[kind]
            print(f"  {name:9s} {st:5d} 스텝: 신뢰도 {c:.3f}, 엔트로피 {e:.3f}, {time.time()-t0:5.1f}s")
            if st in (1000, 50, 10, 4):
                save_image((xs[:64] + 1) / 2, os.path.join(FIG, f"samples-{kind}-{st}.png"), nrow=16, padding=1)
    # 노이즈 사다리: 전방 과정 시각화
    x0 = X[:8].to(dev); rows = []
    for t in [0, 50, 100, 200, 400, 600, 800, 999]:
        rows.append(abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * torch.randn_like(x0))
    save_image((torch.stack(rows, 1).reshape(-1, 1, 28, 28) + 1) / 2, os.path.join(FIG, "forward-ladder.png"), nrow=8, padding=1)
    print("abar(t) at t=0,100,200,400,600,800,999:", [round(abar[t].item(), 4) for t in [0, 100, 200, 400, 600, 800, 999]])
