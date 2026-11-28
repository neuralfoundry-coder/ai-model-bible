"""54장 확장 실습: 클래스 조건부 플로 매칭 + 분류기 없는 가이던스(CFG) 강도 w 스윕.
mini_diffusion.py 의 U-Net·분류기를 재사용한다. MPS 약 10분. STEPS 환경변수로 학습 스텝 조절.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mini_diffusion as md
from torchvision.utils import save_image
dev, X, Y = md.dev, md.X, md.Y
STEPS = int(os.environ.get("STEPS", 3000)); NULL = 10; P_UNCOND = 0.15

class CondUNet(md.UNet):
    def __init__(s):
        super().__init__(); s.lab = nn.Embedding(11, 64)
    def forward(s, x, t, y):
        te = s.tm(md.t_embed(t)) + s.lab(y); h0 = s.inp(x)
        h1 = s.d1(h0, te); h2 = s.d2(F.avg_pool2d(h1, 2), te); m = s.mid(F.avg_pool2d(h2, 2), te)
        u = s.u2(torch.cat([F.interpolate(m, scale_factor=2), h2], 1), te)
        u = s.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), te)
        return s.out(u)

torch.manual_seed(1)
net = CondUNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-4); t0 = time.time()
for s in range(1, STEPS + 1):
    i = torch.randint(0, len(X), (128,)); x1 = X[i].to(dev); y = Y[i].to(dev).clone()
    y[torch.rand(128, device=dev) < P_UNCOND] = NULL            # 15% 조건 삭제
    x0 = torch.randn_like(x1); t = torch.rand(128, device=dev)
    xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
    loss = F.mse_loss(net(xt, t, y), x1 - x0); opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if s % 1000 == 0: print(f"  step {s} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
net.eval()

@torch.no_grad()
def sample(y, w, steps=20):
    x = torch.randn(len(y), 1, 28, 28, device=dev); dt = 1.0 / steps; yn = torch.full_like(y, NULL)
    for k in range(steps):
        t = torch.full((len(y),), k * dt, device=dev)
        vc = net(x, t, y); vu = net(x, t, yn)
        x = x + dt * (vu + w * (vc - vu))
    return x.clamp(-1, 1)

clf = md.train_classifier()
print("\n[CFG 스윕: 숫자별 50장 x 10 = 500장, 오일러 20스텝]")
print("   w   목표 숫자 적중률   신뢰도   클래스 내 다양성(평균 쌍거리)   픽셀 포화율(|x|>0.95)")
y = torch.arange(10, device=dev).repeat_interleave(50)
for w in [0.0, 1.0, 2.0, 3.0, 5.0, 8.0]:
    torch.manual_seed(7); xs = sample(y, w)
    with torch.no_grad(): p = clf(xs).softmax(-1)
    hit = (p.argmax(-1) == y).float().mean().item(); conf = p.max(-1).values.mean().item()
    div = torch.stack([torch.pdist(xs[y == c].flatten(1).cpu()).mean() for c in range(10)]).mean().item()
    sat = (xs.abs() > 0.95).float().mean().item()
    print(f"  {w:3.0f}      {hit:6.1%}        {conf:.3f}          {div:6.2f}                  {sat:.3f}")
    if w in (0.0, 3.0, 8.0):
        save_image((xs.view(10, 50, 1, 28, 28)[:, :8].reshape(80, 1, 28, 28) + 1) / 2,
                   os.path.join(md.FIG, f"cfg-w{int(w)}.png"), nrow=8, padding=1)
