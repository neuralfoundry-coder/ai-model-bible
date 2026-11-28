"""18장 실습 3: 원 위 8개 가우스 혼합(2D)에서 GAN과 RealNVP 흐름 비교 — 모드 덮기와 정확한 가능도 (CPU 1~2분)."""
import math, time, torch, torch.nn as nn
torch.manual_seed(0)
centers = torch.tensor([[math.cos(2*math.pi*k/8), math.sin(2*math.pi*k/8)] for k in range(8)]) * 2.0
def sample(n): return centers[torch.randint(0, 8, (n,))] + 0.05 * torch.randn(n, 2)
def modes(x):  # 각 샘플을 가장 가까운 중심에 배정, 3σ(0.15) 안이면 '좋은 샘플'
    d = torch.cdist(x, centers); md, idx = d.min(1); good = md < 0.15
    cnt = torch.bincount(idx[good], minlength=8); return int((cnt >= 20).sum()), good.float().mean().item()
def mlp(i, o, h=128): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))
# ---- GAN ----
G, D = mlp(2, 2), mlp(2, 1); oG = torch.optim.Adam(G.parameters(), 1e-3, betas=(0.5, 0.999)); oD = torch.optim.Adam(D.parameters(), 1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss(); t0 = time.time(); print("[GAN] 단계  잡은 모드/8  좋은 샘플 비율")
for step in range(1, 5001):
    x = sample(256); fake = G(torch.randn(256, 2))
    lD = bce(D(x), torch.ones(256, 1)) + bce(D(fake.detach()), torch.zeros(256, 1)); oD.zero_grad(); lD.backward(); oD.step()
    lG = bce(D(fake), torch.ones(256, 1)); oG.zero_grad(); lG.backward(); oG.step()
    if step % 1000 == 0:
        with torch.no_grad(): k, g = modes(G(torch.randn(2000, 2)))
        print(f"      {step:5d}   {k}/8        {g:.2f}")
print(f"      ({time.time()-t0:.0f}s)")
# ---- RealNVP ----
class Coupling(nn.Module):
    def __init__(s, flip): super().__init__(); s.flip = flip; s.net = mlp(1, 2)
    def forward(s, x):  # x -> z 방향, log|det| 반환
        a, b = (x[:, 1:], x[:, :1]) if s.flip else (x[:, :1], x[:, 1:])
        st = s.net(a); sc, t = torch.tanh(st[:, :1]), st[:, 1:]
        b = (b - t) * torch.exp(-sc)
        out = torch.cat([b, a], 1) if s.flip else torch.cat([a, b], 1); return out, -sc.sum(1)
    def inverse(s, z):
        a, b = (z[:, 1:], z[:, :1]) if s.flip else (z[:, :1], z[:, 1:])
        st = s.net(a); sc, t = torch.tanh(st[:, :1]), st[:, 1:]; b = b * torch.exp(sc) + t
        return torch.cat([b, a], 1) if s.flip else torch.cat([a, b], 1)
layers = nn.ModuleList([Coupling(i % 2 == 1) for i in range(8)]); opt = torch.optim.Adam(layers.parameters(), 1e-3)
def logp(x):
    ld = torch.zeros(x.size(0))
    for l in layers: x, d = l(x); ld = ld + d
    return -0.5 * (x**2).sum(1) - math.log(2*math.pi) + ld
t0 = time.time(); print("[RealNVP] 단계  평균 -log p(x)  잡은 모드/8  좋은 샘플 비율")
for step in range(1, 5001):
    loss = -logp(sample(256)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0:
        with torch.no_grad():
            z = torch.randn(2000, 2)
            for l in reversed(layers): z = l.inverse(z)
            k, g = modes(z); nll = -logp(sample(5000)).mean().item()
        print(f"          {step:5d}   {nll:6.3f}        {k}/8        {g:.2f}")
print(f"          ({time.time()-t0:.0f}s)")
# 참값: 혼합 분포의 진짜 엔트로피 근사(몬테카를로) = 이론적 최소 -log p
x = sample(20000); comp = torch.distributions.MultivariateNormal(centers, 0.0025 * torch.eye(2).expand(8, 2, 2))
lp = torch.logsumexp(comp.log_prob(x.unsqueeze(1)), 1) - math.log(8)
print(f"참 분포의 -log p(x) 기대값(엔트로피) ≈ {-lp.mean().item():.3f}")
