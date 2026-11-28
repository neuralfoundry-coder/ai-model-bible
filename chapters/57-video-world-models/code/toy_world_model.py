"""57장 실습: 장난감 월드모델 (CPU 1~2분, 다운로드 없음)
환경: 2차원 상자 [-1,1]^2 안의 점. 가운데 x=0 에 벽이 있고 위쪽(y>0.5)에만 통로가 있다.
(1) 무작위 전이로 동역학 모델(MLP) 학습  (2) 여러 스텝 상상 시 오차 누적
(3) 모델 기반 계획(무작위 슈팅 MPC)으로 목표 도달  (4) 드문 사건(벽 충돌)을 놓친 모델의 '벽 통과' 착각과, 실제 경험을 모아 다시 학습하는 반복 루프
(5) 행동 이산화(256구간) 오차
"""
import torch, torch.nn as nn, torch.nn.functional as F, time
torch.manual_seed(0)
A = 0.1                                   # 한 스텝 최대 이동
def step(s, a):
    a = a.clamp(-A, A); n = (s + a).clamp(-1, 1)
    cross = (torch.sign(s[:, 0]) != torch.sign(n[:, 0])) & (torch.maximum(s[:, 1], n[:, 1]) <= 0.5)
    n[cross] = s[cross]                   # 벽에 막히면 제자리
    return n
def dataset(n, avoid_wall=False):
    s = torch.rand(n, 2) * 2 - 1; a = (torch.rand(n, 2) * 2 - 1) * A
    if avoid_wall:                        # 벽 근처(|x|<0.15, y<=0.5) 데이터를 빼 버린 '편향된' 수집
        keep = ~((s[:, 0].abs() < 0.15) & (s[:, 1] <= 0.5)); s, a = s[keep], a[keep]
    return s, a, step(s, a)
class Dyn(nn.Module):
    def __init__(s):
        super().__init__(); s.f = nn.Sequential(nn.Linear(6, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    def forward(s, x, a): return x + s.f(torch.cat([x, a, (x + a) * 4], -1)) * A     # 변화량 예측(입력: 위치, 행동, 이동 후 위치)
def fit(data, steps=5000):
    m = Dyn(); opt = torch.optim.Adam(m.parameters(), 2e-3); S, Aa, N = data
    for _ in range(steps):
        i = torch.randint(0, len(S), (512,)); loss = F.mse_loss(m(S[i], Aa[i]), N[i]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()
t0 = time.time()
D = dataset(20000); good = fit(D)
hit = ((D[2] - D[0]).norm(dim=1) < 1e-6) & (D[1].norm(dim=1) > 1e-3)
print(f"동역학 모델 학습 완료 ({time.time()-t0:.0f}s). 무작위 전이 20,000개 중 벽에 막힌 전이 {int(hit.sum())}개 ({hit.float().mean():.2%})")

# ---- 2) 상상 롤아웃의 오차 누적 ----
with torch.no_grad():
    s0 = torch.rand(500, 2) * 2 - 1; acts = (torch.rand(40, 500, 2) * 2 - 1) * A
    real, imag = s0.clone(), s0.clone(); errs = {}
    for k in range(40):
        real = step(real, acts[k]); imag = good(imag, acts[k]).clamp(-1, 1)
        if k + 1 in (1, 5, 10, 20, 40): errs[k + 1] = (real - imag).norm(dim=1).mean().item()
print("[오차 누적] 상상 롤아웃 길이별 평균 위치 오차:", {k: round(v, 4) for k, v in errs.items()})

# ---- 3), 4) 무작위 슈팅 MPC ----
start, goal = torch.tensor([-0.6, 0.2]), torch.tensor([0.6, 0.2])
@torch.no_grad()
def plan(model, s, H=25, K=1000):
    a = (torch.rand(K, H, 2) * 2 - 1) * A; x = s.expand(K, 2).clone(); cost = torch.zeros(K)
    for h in range(H):
        x = model(x, a[:, h]).clamp(-1, 1); cost += (x - goal).norm(dim=1)
    return a[cost.argmin(), 0], cost.min().item() / H
def run(model, name, T=80):
    torch.manual_seed(3); s = start.clone()[None]; imagined_through = 0; path = [s[0].tolist()]
    for t in range(T):
        a, _ = plan(model, s[0])
        with torch.no_grad(): pred = model(s, a[None])
        s_new = step(s, a[None])
        if (torch.sign(s[0, 0]) != torch.sign(pred[0, 0])) and max(s[0, 1].item(), pred[0, 1].item()) <= 0.5: imagined_through += 1
        s = s_new; path.append(s[0].tolist())
        if (s[0] - goal).norm() < 0.1: break
    d = (s[0] - goal).norm().item(); maxy = max(p[1] for p in path)
    print(f"[계획:{name:10s}] {t+1:2d}스텝, 최종 거리 {d:.3f} ({'도달' if d < 0.1 else '실패'}), 경로 최고 y {maxy:.2f}, "
          f"모델이 '벽을 통과한다'고 상상한 스텝 {imagined_through}회")
    return path
class Oracle:
    def __call__(s, x, a): return step(x, a)
run(Oracle(), "참 동역학")
paths = {}; model = good; S, Aa, N = D
for r in range(4):
    paths[r] = run(model, f"반복 {r}")
    # 실제로 지나간 상태 주변에서 무작위 행동을 시험해 본 '실제 경험'을 데이터에 추가하고 다시 학습
    ps = torch.tensor(paths[r]).repeat(100, 1) + 0.03 * torch.randn(len(paths[r]) * 100, 2)
    ps = ps.clamp(-1, 1); pa = (torch.rand(len(ps), 2) * 2 - 1) * A
    S, Aa, N = torch.cat([S, ps]), torch.cat([Aa, pa]), torch.cat([N, step(ps, pa)])
    torch.manual_seed(10 + r); model = fit((S, Aa, N))
p_good, p_bias = paths[0], paths[3]
# 벽 바로 앞에서 오른쪽으로 미는 행동에 대한 두 모델의 예측
s = torch.tensor([[-0.05, -0.3]]); a = torch.tensor([[0.1, 0.0]])
with torch.no_grad():
    print(f"[벽 앞 예측] 위치 (-0.05,-0.3)에서 오른쪽 0.1 이동 → 실제 {step(s,a)[0].tolist()}, "
          f"처음 모델 {[round(v,3) for v in good(s,a)[0].tolist()]}, 경험 추가 후 모델 {[round(v,3) for v in model(s,a)[0].tolist()]}")

# ---- 5) 행동 이산화 ----
t = torch.linspace(0, 1, 50)
traj = torch.stack([0.3 * torch.sin(6.28 * t), 0.2 * torch.cos(3.14 * t), 0.05 * t], 1)    # 부드러운 3축 궤적(m)
lo, hi = -0.5, 0.5
for bins in [16, 64, 256, 1024]:
    q = ((traj - lo) / (hi - lo) * (bins - 1)).round() / (bins - 1) * (hi - lo) + lo
    print(f"[이산화] {bins:5d}구간: 칸 너비 {(hi-lo)/(bins-1)*1000:6.2f}mm, 최대 오차 {(q-traj).abs().max()*1000:5.2f}mm, 평균 {(q-traj).abs().mean()*1000:5.2f}mm")

# 경로 SVG(실제 출력으로 그림)
import os
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
X = lambda v: 380 + v * 150; Y = lambda v: 205 - v * 150
pl = lambda p, c: '<polyline points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in p) + f'" fill="none" stroke="{c}" stroke-width="3"/>'
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" font-family="Pretendard, sans-serif"><rect width="760" height="400" fill="#F8FAFC"/>'
       f'<text x="380" y="30" text-anchor="middle" font-size="19" font-weight="700">장난감 월드모델로 계획한 실제 경로 (실습 출력)</text>'
       f'<rect x="{X(-1)}" y="{Y(1)}" width="300" height="300" fill="#FFFFFF" stroke="#64748B" stroke-width="2"/>'
       f'<line x1="{X(0)}" y1="{Y(0.5)}" x2="{X(0)}" y2="{Y(-1)}" stroke="#334155" stroke-width="6"/>'
       f'<text x="{X(0)+8}" y="{Y(-0.9)}" font-size="12" fill="#334155">벽</text><text x="{X(0)-20}" y="{Y(0.8)}" font-size="12" fill="#475569">통로</text>'
       + pl(p_good, "#2563EB") + pl(p_bias, "#DC2626") +
       f'<circle cx="{X(-0.6)}" cy="{Y(0.2)}" r="7" fill="#10B981"/><text x="{X(-0.6)-20}" y="{Y(0.2)+24}" font-size="12">출발</text>'
       f'<circle cx="{X(0.6)}" cy="{Y(0.2)}" r="7" fill="#F59E0B"/><text x="{X(0.6)-10}" y="{Y(0.2)+24}" font-size="12">목표</text>'
       '<g font-size="13"><line x1="555" y1="90" x2="585" y2="90" stroke="#2563EB" stroke-width="3"/><text x="592" y="95">반복 0: 무작위 데이터만</text>'
       '<line x1="555" y1="118" x2="585" y2="118" stroke="#DC2626" stroke-width="3"/><text x="592" y="123">반복 3: 실제 경험 추가 후</text></g></svg>')
open(os.path.join(FIG, "03-toy-world-paths.svg"), "w").write(svg)
