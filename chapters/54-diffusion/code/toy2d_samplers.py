"""54장 확장 실습 2: 2차원 장난감 데이터(8개 가우시안 고리)로 플로 매칭을 학습하고
오일러(1차) vs 휸(Heun, 2차) 적분기의 스텝 수별 정확도를 비교한다. 리플로 1회 효과도 측정. CPU 1분 안팎.
산출: figures/06-toy2d.svg (실제 샘플 점으로 그린 산점도)
"""
import math, os, time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
def data(n):
    k = torch.randint(0, 8, (n,)); ang = k * (2 * math.pi / 8)
    return torch.stack([2 * ang.cos(), 2 * ang.sin()], 1) + 0.1 * torch.randn(n, 2)
class Net(nn.Module):
    def __init__(s, h=128):
        super().__init__(); s.f = nn.Sequential(nn.Linear(3, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 2))
    def forward(s, x, t): return s.f(torch.cat([x, t[:, None]], 1))
def train(pairs=None, steps=4000):
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        if pairs is None: x1 = data(512); x0 = torch.randn_like(x1)
        else: i = torch.randint(0, len(pairs[0]), (512,)); x0, x1 = pairs[0][i], pairs[1][i]
        t = torch.rand(512); xt = (1 - t)[:, None] * x0 + t[:, None] * x1
        loss = F.mse_loss(net(xt, t), x1 - x0); opt.zero_grad(); loss.backward(); opt.step()
    return net
@torch.no_grad()
def sample(net, x, steps, method):
    dt = 1 / steps
    for k in range(steps):
        t = torch.full((len(x),), k * dt); v = net(x, t)
        if method == "heun" and k < steps - 1:
            x2 = x + dt * v; v2 = net(x2, t + dt); x = x + dt * (v + v2) / 2
        else: x = x + dt * v
    return x
def score(x):
    """고리 중심까지 평균 거리(작을수록 정확), 모드 커버리지(8개 중 샘플 2% 이상 받은 모드 수)"""
    c = torch.stack([torch.tensor([2 * math.cos(a), 2 * math.sin(a)]) for a in torch.arange(8) * (2 * math.pi / 8)])
    d = torch.cdist(x, c); m = d.min(1).values.mean().item()
    cnt = torch.bincount(d.argmin(1), minlength=8).float() / len(x)
    return m, int((cnt > 0.02).sum())
t0 = time.time(); net = train(); print(f"학습 완료 {time.time()-t0:.0f}s")
z = torch.randn(4000, 2)
print("스텝  적분기  신경망호출  중심거리  모드수")
res = {}
for steps in [1, 2, 4, 8, 32]:
    for m in ["euler", "heun"]:
        x = sample(net, z.clone(), steps, m); nfe = steps if m == "euler" else 2 * steps - 1
        d, k = score(x); res[(steps, m)] = x
        print(f"{steps:4d}  {m:6s}  {nfe:8d}   {d:.3f}    {k}")
print(f"[기준] 진짜 데이터 중심거리 {score(data(4000))[0]:.3f}")
# 리플로: 학습된 모델로 (노이즈, 생성물) 쌍을 만들어 재학습
x1 = sample(net, z.clone(), 64, "heun"); net2 = train((z.clone(), x1))
for steps in [1, 2, 4]:
    d, k = score(sample(net2, torch.randn(4000, 2), steps, "euler"))
    print(f"[리플로 1회] 오일러 {steps}스텝: 중심거리 {d:.3f}, 모드수 {k}")
# 산점도 SVG: 오일러 1, 4, 32 스텝
def panel(x, ox, title):
    pts = "".join(f'<circle cx="{ox+120+p[0]*40:.1f}" cy="{200-p[1]*40:.1f}" r="1.3"/>' for p in x[:1200].tolist() if abs(p[0]) < 2.9 and abs(p[1]) < 2.9)
    return f'<rect x="{ox}" y="80" width="240" height="240" rx="10" fill="#FFFFFF" stroke="#94A3B8"/><g fill="#2563EB" fill-opacity="0.45">{pts}</g><text x="{ox+120}" y="345" text-anchor="middle" font-size="14">{title}</text>'
svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 370" font-family="Pretendard, sans-serif"><rect width="760" height="370" fill="#F8FAFC"/>'
       '<text x="380" y="36" text-anchor="middle" font-size="19" font-weight="700">플로 매칭 2D 실습: 오일러 스텝 수에 따른 샘플(실제 출력)</text>'
       '<text x="380" y="60" text-anchor="middle" font-size="13" fill="#475569">목표 분포: 반지름 2 원 위 8개 가우시안</text>'
       + panel(res[(1, "euler")], 10, "1스텝") + panel(res[(4, "euler")], 260, "4스텝") + panel(res[(32, "euler")], 510, "32스텝") + '</svg>')
open(os.path.join(FIG, "06-toy2d.svg"), "w").write(svg)
