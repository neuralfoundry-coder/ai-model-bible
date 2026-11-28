"""17장 확장 실습: (A) 옵티마이저가 초기화 실수를 가리는가(SGD vs Adam),
(B) Post-Norm vs Pre-Norm의 층별 기울기, (C) BatchNorm train/eval 배치 의존성,
(D) Pre-Norm 잔차 스트림 노름의 깊이별 증가. 합성 데이터, CPU 1분 내외."""
import torch, torch.nn as nn, torch.nn.functional as F, math
torch.set_num_threads(4)
D = 256

# ---------- (A) SGD vs Adam: 같은 50층 ReLU MLP, 초기화만 다르게 ----------
def mlp(init, L=50):
    torch.manual_seed(0)
    layers = [nn.Linear(D, D) for _ in range(L)]
    for l in layers:
        nn.init.zeros_(l.bias)
        if init == 'he': nn.init.kaiming_normal_(l.weight, nonlinearity='relu')
        else: nn.init.normal_(l.weight, 0, 0.1)
    mods = []
    for l in layers: mods += [l, nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(D, 1))
torch.manual_seed(1)
x = torch.randn(512, D); y = (x[:, :8].sum(1, keepdim=True) > 0).float()
print("(A) 50층 ReLU MLP, 200스텝 후 손실 (nan=발산)")
for init in ['he', 'big']:
    row = []
    for optname, lr in [('SGD', 1e-2), ('SGD', 1e-4), ('Adam', 1e-3)]:
        m = mlp(init); opt = (torch.optim.SGD if optname == 'SGD' else torch.optim.Adam)(m.parameters(), lr)
        for _ in range(200):
            opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(m(x), y); loss.backward(); opt.step()
        row.append(f"{optname}(lr={lr:g}) {loss.item():.4f}")
    print(f"  {('He' if init=='he' else 'σ=0.1'):6s} | " + " | ".join(row))

# ---------- (B) Post-Norm vs Pre-Norm: 블록별 기울기 노름 ----------
class Block(nn.Module):
    def __init__(s, pre):
        super().__init__(); s.pre = pre; s.ln = nn.LayerNorm(D)
        s.f = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(s, h):
        return h + s.f(s.ln(h)) if s.pre else s.ln(h + s.f(h))
def stack(pre, L):
    torch.manual_seed(0); return nn.ModuleList([Block(pre, ) for _ in range(L)])
print("\n(B) 24블록 잔차 MLP, 초기화 직후 블록별 첫 Linear 가중치 기울기 노름")
xb = torch.randn(256, D); target = torch.randn(256, D)
for pre in [False, True]:
    blocks = stack(pre, 24); h = xb
    for b in blocks: h = b(h)
    if pre: h = F.layer_norm(h, (D,))
    F.mse_loss(h, target).backward()
    g = [b.f[0].weight.grad.norm().item() for b in blocks]
    print(f"  {'Pre-Norm ' if pre else 'Post-Norm'} | 1블록 {g[0]:.2e}  12블록 {g[11]:.2e}  24블록 {g[23]:.2e}  비(1/24) {g[0]/g[23]:.2f}")

# ---------- (C) BatchNorm: train/eval 모드와 배치 의존성 ----------
print("\n(C) BatchNorm 출력이 같은 배치의 다른 샘플에 의존하는가")
torch.manual_seed(0)
bn = nn.Sequential(nn.Linear(16, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 1))
for _ in range(50):  # 이동 평균 통계 쌓기
    bn(torch.randn(64, 16))
q = torch.randn(1, 16)
others1, others2 = torch.randn(7, 16), torch.randn(7, 16) * 3 + 2
for mode in ['train', 'eval']:
    getattr(bn, mode)()
    with torch.no_grad():
        a = bn(torch.cat([q, others1]))[0].item(); b = bn(torch.cat([q, others2]))[0].item()
    print(f"  {mode:5s} 모드 | 같은 q, 이웃 A와 함께 {a:+.4f} | 이웃 B와 함께 {b:+.4f} | 차이 {abs(a-b):.4f}")

# ---------- (D) Pre-Norm 잔차 스트림 노름의 깊이별 증가 ----------
print("\n(D) Pre-Norm 48블록, 잔차 스트림 RMS (출력 투영 기본 초기화 vs 1/sqrt(2L) 축소)")
for scale in [False, True]:
    blocks = stack(True, 48)
    if scale:
        with torch.no_grad():
            for b in blocks: b.f[2].weight.mul_(1 / math.sqrt(2 * 48))
    h = xb; rms = []
    with torch.no_grad():
        for b in blocks:
            h = b(h); rms.append(h.pow(2).mean().sqrt().item())
    print(f"  {'축소' if scale else '기본'} | 입력 {xb.pow(2).mean().sqrt().item():.2f} → 12블록 {rms[11]:.2f} 24블록 {rms[23]:.2f} 48블록 {rms[47]:.2f}")

# ---------- (E) Post-Norm vs Pre-Norm 학습: 워밍업 유무 ----------
print("\n(E) 24블록, Adam lr=1e-3, 300스텝 회귀 손실 (워밍업 없음 / 선형 워밍업 100스텝)")
torch.manual_seed(2)
xe = torch.randn(512, D); W = torch.randn(D, D) / math.sqrt(D); ye = torch.tanh(xe @ W)
for pre in [False, True]:
    res = []
    for warm in [0, 100]:
        blocks = stack(pre, 24); opt = torch.optim.Adam(blocks.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) if warm else 1.0)
        for step in range(300):
            h = xe
            for b in blocks: h = b(h)
            if pre: h = F.layer_norm(h, (D,))
            loss = F.mse_loss(h, ye); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        res.append(f"워밍업 {warm:3d}: {loss.item():.4f}")
    print(f"  {'Pre-Norm ' if pre else 'Post-Norm'} | " + " | ".join(res))
